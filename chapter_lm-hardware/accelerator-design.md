# Accelerator Design
:label:`sec_lm_accelerator_design`

Sooner or later every practitioner is handed two datasheets and asked which
chip to rent. :numref:`sec_hardware` prepared us for one kind of answer. It
described a GPU by its peak arithmetic rate $P$, its memory bandwidth $\beta$
and its memory capacity $C$. It also explained why the first has outrun the
second: arithmetic units fill the area of a die, while the wires that carry
bytes must leave through its edge. Its table, :numref:`tab_gpu_specs`, held
four GPUs. The parts on offer today are more varied than that. There are
data-center GPUs with stacked memory, consumer cards, chips that cloud
providers design for their own racks, chips with no external memory at all,
and one processor the size of a whole wafer. Every datasheet prints its
largest number in the largest type, and it is rarely the same number twice.

Let us make the question concrete. We want Qwen3-8B, an open model with 8
billion parameters, to write text for one user, one token at a time. Three
parts are on the table: a data-center GPU, a consumer graphics card, and a
chip that keeps all of its memory on the die. The first has nearly five times
the FLOP/s of the second, and the page that describes the third states no
FLOP/s figure at all. Which one writes fastest?

This section's answer is that a chip is a budget. Its designer has a
fixed die area, a fixed number of watts and a fixed length of package edge,
and each number on the datasheet records how much of the budget went where.
Three ratios of datasheet numbers summarize the spending, and they say what
a part is good for before anyone runs a program on it. We compute them for
eighteen parts and draw them in one plane. Then we do what no datasheet can
do for us: we take one chip and measure whether it delivers what its
datasheet says.

```{.python .input #accelerator-design-imports}
%%tab pytorch
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

```{.python .input #accelerator-design-extras}
%%tab pytorch
import pandas as pd
```

The table behind this section is a data file with one row per chip. Every
row carries the page it was transcribed from and the date we read it, because
datasheets change and announced parts ship with other numbers. Where a
vendor states nothing, the cell is empty. We do not estimate.

```{.python .input #accelerator-design-chip-specs}
%%tab pytorch
def chip_specs():  #@save
    """The accelerator table, one row per chip (indexed by name): memory
    (GB, TB/s), on-chip SRAM (MB), dense peaks (TFLOP/s) in 16, 8 and 4
    bits, power (W), scale-up and scale-out bandwidth (GB/s), each row with
    its source and retrieval date. NaN where the vendor states nothing."""
    df = d2l._hw_static('hw-chip-specs').set_index('chip')
    d2l._check_specs(df)  # sources, dates, and the book's four rows
    return df
```

The next cell takes three rows. The H100 is a data-center GPU with stacks of
*high-bandwidth memory* (HBM) inside its package. The RTX 5090 is a consumer
card whose GDDR memory is soldered to the circuit board around the GPU. The
third is the LPU of Groq (the vendor's "language processing unit"), which
has 230 MB of SRAM on the die and no external memory.

Decoding for one user reads every weight once per token, so by the
single-stream bound of :numref:`subsec_hw-two-workloads` a token takes at
least $W / \beta$, where $W$ is the size of the weights in bytes.
`hw_config` fetches the model's configuration without its weights, and
`config_memory` of :numref:`subsec_lm_hf_memory` turns it into bytes. The
column "chips, at least" is the smallest number of chips whose memory holds
the weights. Ignore the "sweep" column for now. It gets a subsection of its
own.

```{.python .input #accelerator-design-three-chips}
%%tab pytorch
specs = d2l.chip_specs()
cfg_8b = d2l.hw_config('Qwen/Qwen3-8B')
W_8b = d2l.config_memory(cfg_8b, 1, 1)['weights']  # bytes in bf16
three = specs.loc[['H100 SXM', 'RTX 5090', 'Groq LPU'],
                  ['mem_type', 'mem_gb', 'mem_bw_tbs', 'p16_tflops']].copy()
three['step_ms'] = W_8b / 1e9 / three.mem_bw_tbs  # GB / (TB/s) = ms
three['sweep_ms'] = three.mem_gb / three.mem_bw_tbs
three['chips'] = np.ceil(W_8b / (three.mem_gb * 1e9)).astype(int)
print(f'Qwen3-8B weights in bf16: W = {W_8b / 1e9:.1f} GB')
d2l.show_table(three, headers={
    'mem_type': 'memory', 'mem_gb': 'GB', 'mem_bw_tbs': 'TB/s',
    'p16_tflops': 'TFLOP/s', 'step_ms': 'W/beta (ms)',
    'sweep_ms': 'sweep (ms)', 'chips': 'chips, at least'})
```

In bf16 the weights of Qwen3-8B occupy 16.4 GB. The H100 needs at least 4.9
ms per token and the RTX 5090 at least 9.1 ms. Nearly five times the
arithmetic gives less than twice the decoding rate, because the rate follows
the bandwidth column, 3.35 against 1.79 TB/s, and the FLOP/s column never
enters. The third row has nothing under TFLOP/s and by far the shortest
time, 0.2 ms. It comes with a condition. One chip holds 230 MB, so the
weights need at least 72 chips, and a token passes through all of them in
turn: each chip reads its share in about 3 microseconds, and 72 such stages
take 0.2 ms. All of these are bounds computed from quoted datasheet values,
and nobody measured them. They are enough to show that three designers spent
their budgets in three ways, and that one column of a datasheet will not
tell us how.

## The Budget of a Chip
:label:`subsec_lm_hw_budget`

:numref:`subsec_hw-shoreline` argued that arithmetic units fill the area of a
die while wires leave through its perimeter, the *shoreline*, so doubling
the side of a die quadruples its compute and only doubles its bandwidth.
That argument treats the die as a square with two properties. Its designer
sees three budgets, and each of them is spent on several things.

The first budget is area. Lithography exposes one field of about 858
$\textrm{mm}^2$ at a time, the reticle limit, and a die made the usual way
is no larger. (The one exception in our table is the Cerebras wafer, which
joins many exposed fields by wires across their borders.) Inside the field
the designer places four kinds of circuit: the matrix units that
produce the FLOP/s, which on a GPU are the tensor cores; on-chip memory
built from SRAM, which holds the registers and the caches; the memory
controllers and the *PHYs*, the analog circuits that drive wires off the
chip; and control logic. Their areas add up to at most one reticle:

$$
A_\textrm{matrix} + A_\textrm{SRAM} + A_\textrm{PHY} + A_\textrm{control}
\;\le\; A_\textrm{reticle} \approx 858\ \textrm{mm}^2.
$$
:eqlabel:`eq_lm_hw_areabudget`

The inequality is trivial and its consequence is not: every square
millimeter of cache is one that computes nothing. Vendors do not publish how
they divide the area, so the datasheet shows only the outcome. GPU designers
keep the SRAM small. The RTX 4090 has 88 MB of cache, a 72 MB L2 cache plus
128 KB in each of its 128 *streaming multiprocessors* (SMs, the blocks of
arithmetic units of :numref:`subsec_hw-gpu`), next to 24 GB of memory. The
H100 has 83 MB next to 80 GB, about a thousandth. The measurements of this
section show what those few megabytes are worth. A chip at the other extreme
spends most of its area on SRAM and has no other memory.

The second budget is power. A datasheet states the watts a chip may draw,
from 250 W for the A100 card in our table to 1,400 W for the B300, and a
rack can deliver and cool only so many of them. The watts are spent on the
same four kinds of circuit, and not evenly: by the figures of
:numref:`subsec_hw-energy`, reading 64 bits from off-chip memory takes about
as much energy as 500 multiplications. How many bytes a design moves per
FLOP therefore decides where its watts go. A chip that reaches its limit has
one remedy, which is to lower its clock. We shall catch our own card doing
so.

The third budget is the edge. Memory and links attach along the perimeter of
the package. Each stack of HBM needs its stretch of edge next to the die,
and so does each group of *SerDes* lanes, the fast serial transmitters
behind NVLink, PCIe and Ethernet. The edge caps the number of memory stacks
and of lanes, and with them the bandwidth to memory and to other chips. Of
the three budgets it is the one that improves most slowly, because the
solder bumps that join a die to its package shrink far more slowly than
transistors do. Designers enlarge it by putting several dies into one
package: the B200 joins two reticle-sized dies, and its eight HBM stacks sit
along the doubled edge.

<!-- Figure slot: fig_lm_hw_chip_budget: a stylized floorplan with the three
budgets annotated (area split among matrix units, SRAM, PHYs and control;
power; package edge with HBM stacks and SerDes lanes); fractions
illustrative. -->

### HBM, GDDR, LPDDR and SRAM
:label:`subsec_lm_hw_memmenu`

What to attach to the edge is a choice among a few kinds of memory.
:numref:`tab_lm_hw_memmenu` lists them, with the DDR memory of a host for
comparison. None of them is best at everything. Each exists because it is
best at one thing.

:Kinds of memory an accelerator can use, with the values of the chips in our table (retrieved November 2026) and of :numref:`subsec_hw-bytes`. A dash means that the page we read states no figure. Cost per GB is a rank, 1 the most expensive.
:label:`tab_lm_hw_memmenu`

| memory | interface | bandwidth | capacity | cost per GB | what it is best at |
|---|---|---|---|---|---|
| SRAM on the die | no package wires | 80 TB/s per chip (Groq LPU) | 0.23 GB per chip; 44 GB on a wafer | 1 | bandwidth without an edge |
| HBM | 1,024 wires per stack up to HBM3e, 2,048 in HBM4 | 0.7–1 TB/s per stack (H100, B200); 1.6–23 TB/s per chip | 40–432 GB per chip | 2 | bandwidth per millimeter of edge |
| GDDR | 384 wires at 21 Gb/s (RTX 4090) | 1.0–1.8 TB/s per card | 24–32 GB per card; 128 GB announced | 3 | bandwidth from ordinary packages on a circuit board |
| LPDDR | — | up to 1 TB/s for a pair of server CPUs | — | 4 | capacity and bandwidth per watt |
| DDR | — | about 0.5 TB/s per CPU socket | hundreds of GB per socket | 5 | capacity per dollar, in replaceable modules |

HBM is the expensive way to turn edge into bandwidth, and the number of
stacks that fit along the edge caps both its bandwidth and its capacity.
GDDR reaches 1 TB/s from memory chips in ordinary packages, which is how a
consumer card affords it. The two cards in our table carry 24 and 32 GB.
The one GDDR part announced with more, Rubin CPX with 128 GB, states no
bandwidth yet. LPDDR, the low-power memory of phones that has moved into
servers, holds and moves bytes on fewer watts than DDR, which suits a part
that must hold much and move little. SRAM on the die has no wires to count:
its bandwidth is whatever the logic around it can absorb, and its capacity
is whatever area is left.

The HBM row can be checked with the rule of :numref:`subsec_hw-bytes`, that
bandwidth is the number of wires times the rate per wire. In the generations
up to HBM3e, a stack talks to the processor over 1,024 data wires, and HBM4
doubles that number. Dividing a chip's memory bandwidth by its number of
stacks and by 1,024 therefore gives the rate of one wire. The H100 uses
five stacks of HBM3 and the B200 eight of HBM3e.

```{.python .input #accelerator-design-hbm-stack}
%%tab pytorch
stack_bits = 1024  # HBM interface width per stack (JEDEC)
stacks = {'H100 SXM': 5, 'B200': 8}
for chip, n_stacks in stacks.items():
    beta = specs.loc[chip, 'mem_bw_tbs']  # TB/s
    rate = beta * 1e12 * 8 / (n_stacks * stack_bits) / 1e9  # Gb/s per pin
    print(f'{chip} ({specs.loc[chip, "mem_type"]}): {beta:.2f} TB/s over '
          f'{n_stacks} stacks x {stack_bits:,} pins = {rate:.1f} Gb/s per pin')
```

A wire of the H100's memory (a pin, in the output) carries 5.2 Gb/s and a
wire of the B200's 7.8 Gb/s. Compare the 21 Gb/s on each wire of the RTX
4090's GDDR: HBM does not win by fast wires. Its wires are a quarter as fast
as those of a graphics card, and there are thirteen times as many of them,
5,120 against 384. From the H100 to the B200 the bandwidth grew 2.4 times, a
factor of 1.6 from the number of stacks and 1.5 from the rate per wire. The
first factor needed the edge of a second die. This is the shoreline argument
in numbers.

## Five Numbers and Three Ratios
:label:`subsec_lm_hw_ratios`

With the budgets in mind, a datasheet shrinks to five numbers. Three we
know: the peak rate $P$ (there is one per number format, and we use the
dense 16-bit rate unless we say otherwise), the memory bandwidth $\beta$ and
the capacity $C$. The other two describe links. The *scale-up* bandwidth is
the rate at which a chip exchanges bytes with the chips it is wired to
directly, over NVLink for example. The *scale-out* bandwidth is the chip's
share of the network interface that connects its server to the rest of a
cluster. The numbers themselves grow with every generation and say little
about a design. Their ratios say what the design favors, and three of them
matter.

The *ridge point* $R = P / \beta$, in FLOP per byte, is the arithmetic a
chip can do in the time it reads one byte (:numref:`sec_perf_model` wrote it
$I^*$). An operation must do at least $R$ FLOPs with every byte it moves, or
the arithmetic units wait for memory. The ridge point is 164 FLOP/byte on
the RTX 4090 and 295 on the H100.

The *sweep time* $C / \beta$ is the time to read all of memory once.
Gigabytes divided by terabytes per second are milliseconds: 24 GB at 1.008
TB/s give 23.8 ms on the RTX 4090. (A vendor's gigabyte is usually a binary
one, which makes such a time a few percent short. No conclusion below
depends on it.)

The *link bytes per FLOP*, a link's bandwidth divided by $P$, say how much a
chip can tell its neighbors about what it has computed. There is one such
ratio for each kind of link. Take the scale-up link of the H100. Its NVLink
moves 450 GB/s in each direction against 989 TFLOP/s, one byte sent for
every 2,200 FLOPs, while the chip reads a byte of its own memory for every
295. An H100 reads seven bytes of its own memory in the time it sends one to
a neighbor. The ratio returns when this chapter splits a model across chips.

Three habits of datasheets need care when these ratios are computed. The
first concerns $P$. Several vendors print a rate "with sparsity" that is
twice the dense rate and assumes that half of the weights have been pruned
to zero. Our table holds *dense* rates only, and mixing the two is the
commonest error in reading a datasheet. The second concerns links. Vendors
state a link as the sum of both directions, so the 900 GB/s printed for the
H100 is 450 GB/s each way. Our table stores what the vendor prints, while
:numref:`tab_gpu_specs` counts one direction. The third concerns $\beta$.
The memory bandwidth of a part with several dies is the sum over the dies:
each die reads its own stacks at its share of that rate, and its neighbor's
only through the link between the dies.

`derive_ratios` adds the ratios to the table, together with the on-chip SRAM
as a fraction of memory, which we used above. It divides the link figures as
the vendor prints them, so for the H100 its scale-up ratio is twice the one
we just computed by hand.

```{.python .input #accelerator-design-derive-ratios}
%%tab pytorch
def derive_ratios(df):  #@save
    """Add the design ratios to a chip table: the ridge point (FLOP/byte,
    dense 16-bit), the sweep time C / beta (ms), the scale-out and
    scale-up bytes per FLOP, and on-chip SRAM as a fraction of memory."""
    out = df.copy()
    out['ridge16'] = df.p16_tflops / df.mem_bw_tbs  # TFLOP/s over TB/s
    out['sweep_ms'] = df.mem_gb / df.mem_bw_tbs
    flops = df.p16_tflops * 1e12
    out['net_bytes_per_flop'] = df.scaleout_gbs * 1e9 / flops
    out['scaleup_bytes_per_flop'] = df.scaleup_gbs * 1e9 / flops
    out['hbm_fraction_sram'] = df.sram_mb / (1000 * df.mem_gb)
    return out
```

### The Design Plane
:label:`subsec_lm_hw_plane`

Two of the ratios make a map. The next cell places every chip by its sweep
time (horizontal) and its ridge point (vertical); the area of a marker is the
chip's memory capacity. A chip whose vendor states no dense 16-bit rate has
no ridge point and goes to the strip below the plane, by sweep time alone.

```{.python .input #accelerator-design-ratios-plane}
%%tab pytorch
ratios = d2l.derive_ratios(specs)
d2l.plot_chip_plane(ratios)
```

Start with the main panel. Height says how much arithmetic a chip has for
each byte it can read. Parts near the top are built for work that does
hundreds of FLOPs with every byte: the H100 sits at 295 FLOP/byte, the TPU
v7 and the MI355X at 313. Lowest are the RTX 5090 at 117, the A100 with 80
GB at 153 and the RTX 4090 at 164. Left means a short sweep. Training wants
the top of the plane and a large marker, since each weight meets thousands
of tokens and the optimizer's state must fit. Prefill wants the top and
cares less about the marker. Decoding wants the left edge, for a reason that
the next subsection derives.

Now look at the scale of the horizontal axis. Every part with off-chip
memory lies between 15 and 39 ms, although the capacities differ by more
than a factor of ten. :numref:`subsec_hw-two-workloads` found sweep times
near 20 ms for four GPUs. Across four vendors and six years of parts the
sweep time stays within a factor of three. Then look at the strip. It holds
two HBM parts whose vendors state no 16-bit rate, the MI455X and Trainium3,
and beside them the two SRAM-only parts, which sweep their memory in two to
three microseconds. On the strip's logarithmic axis these two sit four
orders of magnitude to the left of everything else, and no part with
off-chip memory comes anywhere near them. One part is missing altogether:
Rubin CPX states neither a bandwidth nor a 16-bit rate yet, so it has
neither coordinate.

Nothing in this plot was measured. Where a chip sits is a fact about its
datasheet, and it would be the same if the chip had never been powered on.

### The Sweep-Time Floor
:label:`subsec_lm_hw_sweep_floor`

Why should decoding care about the sweep time?
:numref:`subsec_hw-two-workloads` answered for one stream: if the weights
fill the card, each token reads $C$ bytes and takes $C / \beta$. One stream
on a full card is a rare way to run a GPU, though. A server batches many
users, each with a cache of its own. Does batching escape the bound?

Let us count the bytes of one decode step that serves $b$ sequences of $L$
tokens each. The step reads the weights once, $W$ bytes, whatever the batch.
For each sequence it also reads that sequence's key–value cache of
$L k_\textrm{KV}$ bytes, where $k_\textrm{KV}$ is the cache that one token
leaves behind. Qwen3-8B stores a key and a value for 8 heads of width 128 in
each of its 36 layers, so in bf16 it leaves
$k_\textrm{KV} = 2 \cdot 36 \cdot 8 \cdot 128 \cdot 2$ bytes, or 144 KiB. The
step cannot finish before these bytes have been read, so it takes at least

$$
t_\textrm{step} \;\ge\; \frac{W + b L k_\textrm{KV}}{\beta}.
$$

The numerator is also what the step keeps in memory, so it cannot exceed
$C$. Now an operator adds sequences for as long as they fit, because every
added sequence yields tokens. When the card is full,
$W + b L k_\textrm{KV} = C$ and

$$
t_\textrm{step} \;\ge\; \frac{C}{\beta}.
$$
:eqlabel:`eq_lm_hw_sweep_floor`

The model, the batch and the context length have all dropped out. A full
card completes at most one step per sweep, whatever it is full of. In plain
decoding a step yields one token for each sequence, so a full card gives
each user at most one token per sweep. Batching is how a card gets full, so
it leads to the bound and not around it.

Take the A100 PCIe card with 40 GB at 1.555 TB/s. Its sweep takes
$40 / 1.555 = 25.7$ ms, so no model that fills this card and decodes one
token per step gives a user more than 39 tokens per second.

The bound has a consequence that surprises at first. Compressing the weights
does not lower the floor of a full card. Weights of half the size leave room
for more sequences, the operator adds them, and the step reads $C$ bytes as
before. Compression serves more users. It serves each of them faster only
while memory is left empty.

Can more cards help? Under *tensor parallelism*, $c$ chips each hold one
slice of every weight matrix and work on the same token at once. Together
they hold $cC$ bytes and read them at $c\beta$, and
$cC / (c\beta) = C / \beta$. Eight A100s sweep eight times the memory at
eight times the bandwidth and arrive at the same 26 ms. More chips serve more
users or a larger model. Once they are full, they serve no user faster. The
floor belongs to the design of the chip, and only three things lower it: a
chip with a shorter sweep, memory that is left empty, or a model that does
not read all of its weights in every step, such as the mixture of experts
of exercise :exref:`ex_lm_hw_accel-moe-floor`. A fourth remedy leaves the
floor where it is and gets more out of each step: a step that checks several
drafted tokens at once can hand a user several tokens per sweep. This is the
idea of speculative decoding (:numref:`sec_lm_speculative`).

`sweep_floor` computes the bound for a table of chips. A server leaves
headroom for activations and for the allocator, so the function fills only a
fraction $\mu = 0.9$ of memory. It finds the largest batch $b_\textrm{max}$
of $L$-token sequences that fits beside the weights, the step time at that
batch, and the token rate per user that the step time allows.

```{.python .input #accelerator-design-sweep-floor-def}
%%tab pytorch
def sweep_floor(specs, cfg, L, mem_util=0.9):  #@save
    """The decode floor of a model that fills each chip: the largest batch
    b_max of sequences of L tokens whose weights W and KV cache fit
    mem_util of memory, the step time (W + b_max L k_KV) / beta that every
    step at that batch needs (ms), and the per-user token rate it allows."""
    mem = d2l.config_memory(cfg, L, 1)
    W, kv = mem['weights'], mem['kv_cache']  # bytes; KV of one sequence
    C, beta = specs.mem_gb * 1e9, specs.mem_bw_tbs * 1e12
    b_max = np.floor((mem_util * C - W) / kv)
    b_max = b_max.where(b_max >= 1)  # NaN: the weights alone do not fit
    floor_ms = (W + b_max * kv) / beta * 1e3
    return pd.DataFrame({'sweep_ms': C / beta * 1e3, 'b_max': b_max,
                         'floor_ms': floor_ms, 'user_tps_max': 1e3 / floor_ms})
```

We run it for Qwen3-8B with 8,192 tokens of context on the fifteen chips
that have off-chip memory and state a bandwidth. One such sequence has 1.2
GB of cache, five times the memory of a Groq chip, so the SRAM-only parts
need a different calculation, which follows the table. With $\mu = 0.9$ the
printed floor is about nine tenths of the sweep time: expect 23 ms for the
A100 PCIe card where the full card gave 25.7.

```{.python .input #accelerator-design-sweep-floor}
%%tab pytorch
L = 8192  # tokens per sequence
off_chip = specs[specs.mem_type != 'SRAM']
floor = d2l.sweep_floor(off_chip, cfg_8b, L).dropna()
d2l.show_table(floor.sort_values('floor_ms'), digits={'b_max': 0}, headers={
    'sweep_ms': 'sweep (ms)', 'b_max': 'b_max', 'floor_ms': 'floor (ms)',
    'user_tps_max': 'tokens/s per user'})
```

The chips differ by a factor of almost eighty in how many users they serve
and by less than three in how fast they serve each of them. The batch that
fits runs from 4 sequences on the RTX 4090 to 308 on the MI455X. The floors
run from 13.5 to 35 ms, which is 28 to 74 tokens per second for each user.
The reason is in the table itself. From the A100 of 2020 to the Rubin GPU of
2026, designers added bandwidth roughly in step with capacity, so the
quotient of the two stayed where it was. Where they did not, the floor
moved. The two A100 rows share a die. The 80 GB card has twice the memory
and 1.3 times the bandwidth of the 40 GB card, and its floor is half again
as high: by this bound, the larger card is the slower one for each user.

Forty tokens per second is faster than anyone reads. It is slow for a model
that reasons for 10,000 tokens before it answers, whose user waits four
minutes.

An SRAM-only chip makes the opposite choice. Its sweep takes microseconds
and its difficulty is capacity: the model has to be cut into pieces the size
of a chip. Let a chip have $S_c$ bytes of SRAM, of which a fraction $\eta$
can hold weights while the rest holds activations and buffers. A model of
$W$ bytes then occupies $N_c = \lceil W / (\eta S_c) \rceil$ chips. A token
passes through them in turn, and if it spends a time $t_\textrm{stage}$ in
each, it costs $N_c\, t_\textrm{stage}$ chip-seconds, which a rental price
turns into dollars. We take $\eta = 0.8$. It is our assumption and not a
vendor's figure, and the cell prints it.

```{.python .input #accelerator-design-sram-chips-def}
%%tab pytorch
def sram_chips_needed(model_bytes, sram_bytes, eta=0.8):  #@save
    """Chips of sram_bytes each that hold model_bytes when a fraction eta
    of every chip is usable (the rest holds activations and buffers)."""
    return math.ceil(model_bytes / (eta * sram_bytes))
```

We count chips for Qwen3-8B and for a dense 70B configuration: layers of
Qwen3's design with the dimensions of Llama 3 70B (80 layers of width
8,192), 70.6 billion parameters in all.

```{.python .input #accelerator-design-sram-chips}
%%tab pytorch
eta = 0.8  # usable fraction of each chip's SRAM
W_70b = d2l.config_memory(d2l.HW_SHAPES['dense-70b'], 1, 1)['weights']
for chip in ('Groq LPU', 'Cerebras WSE-3'):
    S_c = specs.loc[chip, 'mem_gb'] * 1e9
    for model, W in (('Qwen3-8B', W_8b), ('dense 70B', W_70b)):
        N_c = d2l.sram_chips_needed(W, S_c, eta)
        print(f'{model} ({W / 1e9:.0f} GB) on {chip} ({S_c / 1e9:g} GB '
              f'each, eta {eta}): {N_c} chip{"s" if N_c > 1 else ""}')
```

Qwen3-8B occupies 90 chips of the Groq kind and the 70B configuration 767.
The 90 exceed the 72 of the opening because only $\eta = 0.8$ of each chip
holds weights. The wafer holds the first model on one chip and the second on
five. So the microsecond sweep comes with a long parts list: 767 chips, and
the links between them, for a model whose weights fit the memory of one
B200. The design gives up capacity per chip, of which GPUs have most, to get
bandwidth, of which they have least. GPU vendors have noticed. In December
2025 NVIDIA took a non-exclusive license to Groq's inference technology.
And :citet:`He.Huang.Mu.ea.2025` show what it takes to lay out a language
model on a wafer.

## Measurements of One Chip
:label:`subsec_lm_hw_measure`

Everything so far came from datasheets. A datasheet is the vendor's
statement of the best case, and a chip in a server runs at whatever clock,
temperature and power limit it finds there. So we measure. The object is one
card of *the box*, as this chapter calls the machine this book is built on:
four RTX 4090 cards in one PCIe server (:numref:`fig_pcie_topology`). We
climb the memory hierarchy of :numref:`subsec_hw-bytes` level by level, then
the number formats, and compare each result with its datasheet figure.
Microbenchmarks of this kind are an established way to dissect a GPU
:cite:`Abdelkhalik.Arafa.Santhi.ea.2022,Luo.Fan.Li.ea.2024`. Ours are small
enough to run in a notebook.

A measurement is as good as its protocol, and ours is the same in every
section of this chapter, so we state it once. A kernel is warmed up and then
timed on the GPU at least five times, and we keep the median. Each series of
measurements runs in three separate processes. The number we report is the
median of the three medians, and the spread between the processes is the
noise that a difference between two rows must exceed before we call it one.

The tables and plots below show such a *recorded run* on the box. When you
execute a cell, it measures a few points again on your GPU and prints them
in one line, the *live check*: on an RTX 4090 as the largest difference from
the recorded run, on any other GPU as your values. We rest no claim about
the hardware on that line, but it teaches caution. In this section it reads
up to 8% on the very card of the recorded run, on another day, and another
RTX 4090 in the box answers about 10% more slowly from its L2 cache at the
same clocks. Cards of one model are not copies of each other, and a card is
not a copy of itself from one day to the next. The spread between processes
tells us which rows of one run differ. It does not promise the second digit
to a reader who repeats the run.

Finally, we do not fix the card's clock. The card chooses its own under each
load, so every rate is recorded together with the clock and the power at
which it was measured.

First the object itself. `env_fingerprint` collects what identifies the card
and its software. Every measured point is written to a log together with
this record.

```{.python .input #accelerator-design-fingerprint}
%%tab pytorch
env = d2l.env_fingerprint()
d2l.show_env(env)
```

Two lines matter later. The power limit of 450 W is a setting: it can be
moved between 150 and 510 W. And the highest clock the card may choose, 3.12
GHz, lies well above the 2.52 GHz at which :numref:`subsec_hw-gpu` computed
the datasheet peaks. Which clock the card does choose depends on the load,
as we shall see. The PCIe line shows the link to the host idling at its
slowest generation. Nothing in this section uses that link.

### Memory Bandwidth

We begin with memory. Two kernels stream an array of fp32 numbers: a read
sums it, and a copy writes it to a second array. The copy moves every byte
twice, once in and once out, and we count both. Quoted bandwidths differ by
a factor of two when this is left unsaid. We vary the *working set*, the
size of the array, from 256 KiB to 4 GiB, because :numref:`sec_perf_model`
warned that operands small enough for the L2 cache can exceed $\beta$. On
this card the L2 cache has 72 MB (72 MiB, by the card's own report). By how
much such operands exceed $\beta$ is the question. The curve of rate against
working set has one step for each level of the memory hierarchy, and we call
it the *bandwidth ladder*.

Small working sets need one precaution. Launching a kernel takes a few
microseconds, in which this card could have read megabytes, so a single pass
over 256 KiB would time the launch. The read kernel therefore passes over a
small array many times within one launch, at least 256 MiB in all. The copy
is replayed from a *CUDA graph*, a recorded sequence of kernels that runs
without returning to Python between them.

```{.python .input #accelerator-design-copy-bench}
%%tab pytorch
def hw_copy_bench(nbytes, kind='copy', repeats=20, graph=True):  #@save
    """Bandwidth (GB/s) of streaming nbytes of fp32 on the GPU: 'read'
    reads them `passes` times in one kernel (passes x nbytes moved), 'copy'
    copies them once (2 nbytes: read + write). Returns gbs, ms per call
    (median of repeats) and its MAD."""
    x = torch.empty(nbytes // 4, device='cuda').uniform_()
    if kind == 'read':
        passes = max(1, 2**28 // nbytes)  # at least 256 MiB per kernel
        fn, moved = (lambda: d2l.read_passes(x, passes)), passes * nbytes
    else:
        y = torch.empty_like(x)
        fn, moved = (lambda: y.copy_(x)), 2 * nbytes
    ms, mad = d2l._hw_stats(d2l._hw_time(fn, repeats, graph))
    return dict(gbs=moved / ms / 1e6, ms=ms, mad=mad)
```

`hw_bandwidth_ladder` runs this function over the working sets, and
`plot_ladder` draws the rates with the datasheet line. Expect a plateau just
below 1,008 GB/s on the right and something faster on the left.

```{.python .input #accelerator-design-ladder}
%%tab pytorch
ladder = d2l.hw_bandwidth_ladder(sizes=2**np.arange(18, 33),
                                 kinds=('read', 'copy'))
d2l.plot_ladder(ladder, specs,
                reference=d2l.hw_campaign_log('a100-microbench'))
```

Above 1 GiB the read delivers 950 GB/s, 94% of the 1,008 GB/s on the
datasheet, and the copy 920 GB/s with reads and writes both counted. For
streaming, the datasheet is right to within a few percent.

The left half of the plot is what the datasheet does not mention. For
working sets from 4 to 64 MiB the read runs at 5,000 GB/s, five times the
rate of DRAM: after the first pass the array lives in the L2 cache, and the
wires to memory are idle. (The printed line averages over 4 to 36 MiB, the
sizes that fit into half of the cache.) The cliff comes where the array
stops fitting, between 64 and 128 MiB for the read. The copy falls one step
earlier, because it needs its source and its destination in the cache
together.

Below 4 MiB both curves fall again, for different reasons. Every copy is a
kernel of its own with a fixed cost, which a small copy cannot hide. The
read pays for its launch once, but to keep all SMs busy on a small array our
kernel gives each of them a smaller block, and fewer loads are then underway
at any moment. When we measure latency below, we shall see that the loads
underway are what bandwidth is made of. The left end of the read curve says
more about our kernel than about the cache.

A kernel that keeps its working set below a few tens of MiB sees a card with
five times the bandwidth of its datasheet. Remember this number. The next
section is built on it.

The last line of the output says that the same measurements have not yet
been run on an A100; C-T2 is the code of that planned run. We return to it
at the end of the section.
<!-- campaign: lm-hw-a100-microbench-v1 -->

### Arithmetic Rate by Number Format

Now the arithmetic. One product of two matrices of 8,192 rows and columns is
about a trillion FLOPs and lies far above the ridge point, so its speed is
the compute roof of the format it runs in. We time it in five formats. fp32
runs on the ordinary arithmetic units. tf32 runs on the tensor cores, with
fp32 numbers in memory and a 10-bit mantissa in the multiplier. bf16 and
fp16 are the two 16-bit formats, and fp8 stores one byte per number.
:numref:`subsec_hw-gpu` derived the datasheet peaks of this card from its
clock: 82.6 TFLOP/s for fp32 and tf32, 165 for the 16-bit formats and 330
for fp8. It called the last figure nominal, because nothing in that chapter
exercised it. Here we exercise it.

fp8 needs one extra step. Its E4M3 format has a sign, 4 exponent bits and 3
mantissa bits, and its largest value is 448. Each matrix is therefore
divided by a scale that puts its largest entry near 448 before it is
rounded, and the product is multiplied by both scales afterwards. We take
the quantizer from :numref:`sec_lm_low_precision` and let `torch._scaled_mm`
apply the scales. Tensor cores for fp8 exist on this card's generation and
on later ones. On an older GPU `hw_matmul_op` refuses the format, and
`hw_dtype_ladder` skips it and records why.

```{.python .input #accelerator-design-matmul-bench}
%%tab pytorch
def hw_matmul_op(m, n, k, dtype, device='cuda'):  #@save
    """A zero-argument (m x k) @ (k x n) product in a format: 'fp32',
    'tf32' (both FP32 storage), 'bf16', 'fp16', or 'fp8' (E4M3 with
    per-tensor scales through torch._scaled_mm, bf16 output; only on a GPU
    with fp8 tensor cores)."""
    if dtype == 'fp8' and not d2l.has_fp8_cores(device):
        raise ValueError(f'fp8 needs fp8 tensor cores (sm_89 or newer); '
                         f'{d2l.device_name(device)} has none')
    A = torch.randn(m, k, device=device)
    B = torch.randn(n, k, device=device)  # B.T is (k, n), column-major
    if dtype == 'fp8':
        (A8, s_A), (B8, s_B) = (d2l.fp8_quant(X, granularity='tensor')
                                for X in (A, B))
        return lambda: torch._scaled_mm(A8, B8.T, scale_a=s_A, scale_b=s_B,
                                        out_dtype=torch.bfloat16)
    store = {'fp32': torch.float32, 'tf32': torch.float32,
             'bf16': torch.bfloat16, 'fp16': torch.float16}[dtype]
    A, Bt = A.to(store), B.to(store).T
    return lambda: A @ Bt

def hw_matmul_bench(m, n, k, dtype, repeats=20, graph=True):  #@save
    """TFLOP/s of hw_matmul_op (2 m n k FLOPs per product): tflops, ms per
    product (median of repeats) and its MAD."""
    fn = hw_matmul_op(m, n, k, dtype)
    with d2l._hw_tf32(dtype == 'tf32'):
        ms, mad = d2l._hw_stats(d2l._hw_time(fn, repeats, graph))
    return dict(tflops=2 * m * n * k / ms / 1e9, ms=ms, mad=mad)
```

`hw_dtype_ladder` warms the card for a second in each format, times the
product, and records the SM clock and the board power while it runs. Expect
the 16-bit rates near 165 TFLOP/s and fp8 near twice that.

```{.python .input #accelerator-design-dtype-ladder}
%%tab pytorch
dtypes = d2l.hw_dtype_ladder(n=8192,
                             formats=('fp32', 'tf32', 'bf16', 'fp16', 'fp8'))
```

bf16 reaches 160 TFLOP/s, 97% of the datasheet, and fp8 reaches 330, 99% of
its figure and twice the bf16 rate. The nominal fp8 number is real. Together
with the read at 94%, these are the results of the section that matter: on
one large operation, this card delivers its datasheet, give or take a few
percent. The spread column says how far to trust a row within this run. The
three processes agree within 1.4% at worst, so a difference of several
percent between two rows is not noise.

Two rows look wrong, tf32 above its datasheet at 106% and fp32 far below at
55%. The clock column explains the first and less than half of the second. A
datasheet peak is a rate at one clock, here 2.52 GHz. The card ran tf32 at
2.73 GHz, a clock at which the datasheet's peak scales to 108%, and it
reached 106%. It ran fp32 at 2.07 GHz, where the peak scales to 82%, and it
reached 55%. The low clock is the power budget at work. In this row the
board drew 464 W, more than in any other and a little above its limit of
450 W, and a card at its limit lowers its clock. A third of what the clock
allows is still missing. The table does not say where it goes, and an
exercise takes up the question. The details can be forgotten. The habit
cannot: a rate without its clock and its power is half a measurement.

The third oddity is only half explained. bf16 and fp16 share one datasheet
peak, yet fp16 is 8 points behind, at 150 against 160 TFLOP/s. A profile
shows that the library chooses a different kernel for fp16 than for bf16 at
this size. In a separate run that alternated the two formats, this kernel
did a little less work per clock cycle and drew more power at the same
clock, and with the clock left free the card held a lower clock for fp16.
Our table shows the same gap, 2.49 against 2.58 GHz, although one pair of
clock readings would not prove it. Together these effects account for about
five of the eight points. We have not measured where the rest goes.

One format is missing from the table. Blackwell cards have tensor cores for
4-bit formats. This card has none, and :numref:`sec_lm_low_precision`
simulates those formats on it. The next cell times a native 4-bit product
where the hardware exists, on a branch that we have not been able to run on
such a card ourselves. On the box it measures nothing and prints two lines
that say so (`sm_89` is the architecture name of this card, `sm_100` and
`sm_120` are those of Blackwell cards).

```{.python .input #accelerator-design-the-format-ladder-1}
%%tab pytorch
fp4 = d2l.hw_fp4_matmul(n=8192, formats=('nvfp4', 'mxfp4'))
```

### On-Chip Memory and Latency

Two levels of the hierarchy remain, and both are on the chip. The first is
the memory closest to the arithmetic. On this card the L1 cache and the
*shared memory* that a kernel may use as scratch space are one SRAM of 128
KB per SM, which delivers 128 bytes per clock cycle. With 128 SMs and a
clock of 2.6 GHz the card can therefore load at most
$128 \cdot 128 \cdot 2.6 \times 10^9$ bytes per second, or 43 TB/s. We test
the bound with a kernel in which every SM reads a small block over and over.
It is a plain loop and not a tuned kernel.

The second is latency, the time until the first byte arrives. Bandwidth
kernels hide it, because thousands of their loads are in flight at once. To
see it, one thread follows a chain of pointers laid out as a random cycle
through the working set. The address of each load is the result of the one
before, so no two loads overlap, and the time per load is the latency of
whichever level the working set fits in.

```{.python .input #accelerator-design-smem-latency}
%%tab pytorch
smem = d2l.hw_smem_bench()
lat = d2l.hw_latency_bench(sizes=2**np.arange(12, 31))
d2l.plot_latency(lat)
```

L1 delivers 36 TB/s, 86% of the bound and nearly forty times the rate of
DRAM. The latency curve has three levels, with steps near the sizes of the
two caches: 17 ns per load while the chain fits in the L1 cache of one SM,
98 ns while it fits the L2 cache, and 220 ns from DRAM.

Put bandwidth and latency side by side. L2 answers only about twice as fast
as DRAM and delivers five times the bytes. And one thread that waits for each
load before it issues the next receives four bytes every 220 ns from DRAM,
which is 18 megabytes per second, on a card that streams 950 gigabytes per
second. The factor of fifty thousand between the two rates is the loads that
a streaming kernel keeps in flight: 950 GB/s times 220 ns is about 210 KB
underway at any moment, the quantity that :numref:`subsec_hw-gpu` estimated
with Little's law. It is also the likely reason for the left end of the
read curve: a kernel with few loads underway is bound by latency and not by
bandwidth. On a GPU, bandwidth is a property of the card, and latency is
what a program suffers when it cannot issue its loads in advance.

### Datasheet and Measurement

The last cell of the recorded run puts every level next to its reference.

```{.python .input #accelerator-design-datasheet-vs-measured}
%%tab pytorch
d2l.datasheet_vs_measured(specs.loc['RTX 4090'], ladder, dtypes, smem, fp4)
```

The L2 row has no reference because no vendor publishes one, and the
reference of the L1 row is the bound we computed, as the footnote of the
table says. The datasheet is the design, and the measurement is the
calibration. Where the datasheet has a number, the calibration of this card
came out within a few percent for the stream and for bf16 and fp8, the
formats this part trains and serves in. Where the datasheet is silent, the
measurement found the most: the caches are worth a factor of five and a
factor of forty in bandwidth.

### The Same Measurements on an A100
:label:`subsec_lm_hw_a100_twin`

The larger experiments of this part are designed for a data-center chip, the
A100 PCIe card with 40 GB, whose row has appeared in the plane and in the
floor table. It differs from the RTX 4090 in each budget: HBM in place of
GDDR, at 1,555 GB/s; 108 SMs; an L2 cache of 40 MB; a limit of 250 W; and no
tensor cores for fp8. We have not yet run this section's measurements on it.
Until we have, the cell below prints the datasheet column alone.
<!-- campaign: lm-hw-a100-microbench-v1 -->

```{.python .input #accelerator-design-a100-twin}
%%tab pytorch
d2l.datasheet_vs_measured(specs.loc['A100 PCIe 40 GB'],
                          d2l.hw_campaign_log('a100-microbench'))
```

Here is what we predict, stated so that the run can prove us wrong. The
streaming read reaches at least 85% of the datasheet, about 1,320 GB/s or
more; the RTX 4090 reached 94% of its own figure. Small working sets are
read at a multiple of that rate, and the plateau ends earlier than on the
RTX 4090, whose read held it up to 64 MiB. Where it ends we predict only
loosely. The A100's L2 cache is divided into two partitions, each serving
the SMs wired to it. If both partitions come to hold the whole array, the
plateau ends near 20 MB, and if each holds its half, near 40. The format
table has no fp8 row and records that the card has no fp8 tensor cores. One
run of this section's microbenchmarks on one A100 PCIe card with 40 GB
settles all three. A read below 85% would send us to the card's clock and to
other processes on the card before we believed it. Until the run exists, no
number of the RTX 4090 stands in for one of the A100.
<!-- campaign: lm-hw-a100-microbench-v1 -->

Whatever the A100 returns, both tables describe the kindest case there is:
one operation on one large array, in a format the hardware likes. One matrix
product reached 97% of the datasheet. Attention is two products with a
softmax between them, and a library that runs them one after the other
writes every score to memory and reads it back. What must a kernel do to
keep the 97%? :numref:`sec_lm_kernels` takes up the question.

## Summary

A chip is a budget of die area, power and package edge, and its datasheet
records how the budget was spent: area on arithmetic and on-chip SRAM, edge
on memory stacks and link lanes. Three ratios of datasheet numbers place a
part before any program runs on it: the ridge point $P / \beta$, the sweep
time $C / \beta$ and the link bytes per FLOP. The sweep time is a floor on
the time of one decode step of any model that fills the chip, at every batch
size and on any number of chips in tensor parallelism. Across fifteen
chips with off-chip memory this floor stays between 13.5 and 35 ms at 90% of
memory, whereas SRAM-only chips sweep in microseconds and need tens to
hundreds of chips for one model. On one large operation an RTX 4090 delivers
its datasheet to within a few percent: 94% of the bandwidth and 97 to 99% of
the bf16 and fp8 peaks in our recorded run. Its L2 cache serves working sets
of a few tens of MiB at five times the rate of DRAM. The same measurements
on an A100 are a prediction that one run will settle.

## Exercises

1. **The floor of a mixture of experts.** A mixture-of-experts model has
   shared weights of $W_s$ bytes and $E$ experts of $W_e$ bytes each, of
   which every token uses $K$.
    1. Write the lower bound on the step time of one sequence of $L$ tokens,
       and compare it with $C / \beta$ when $W_s + E W_e$ fills the card.
    1. A batch of $b$ tokens routes each token to $K$ experts uniformly at
       random. Show that the expected number of experts that the step reads
       is $E \bigl(1 - (1 - K/E)^b\bigr)$, and write the step-time bound for
       the batch.
    1. For $E = 128$ and $K = 8$, at which batch size does a step read half
       of the experts? What does this say about the floor of a full card
       that serves many users?
   :exlabel:`ex_lm_hw_accel-moe-floor`

1. **A wafer for a large model.** Qwen3-235B-A22B has 235 billion
   parameters, of which a token uses 22 billion.
    1. How many wafers of 44 GB hold it in bf16 at $\eta = 0.8$? How many
       chips of 0.23 GB?
    1. Suppose the time a token spends on a chip is proportional to the
       bytes it reads there. Compare the chip-seconds per token of this
       model with those of a dense model of the same total size.
    1. How many GPUs of 80 GB hold the same weights at $\mu = 0.9$? By the
       previous exercise, why can they serve one user faster than their
       sweep time suggests?
   :exlabel:`ex_lm_hw_accel-wafer`

1. **The floor by hand.** Use $W = 16.4$ GB and $k_\textrm{KV} = 144$ KiB
   for Qwen3-8B.
    1. Find $b_\textrm{max}$ of the RTX 4090 at $L = 8{,}192$ and
       $\mu = 0.9$. Its row prints a floor of 21.0 ms although
       $0.9 \cdot 23.8 = 21.4$ ms. Where do the missing 0.4 ms come from,
       and for which chips of the table is this gap largest?
    1. What is the longest context of a single sequence that an RTX 4090
       holds at $\mu = 0.9$, and what is its step-time bound there?
    1. Quantize the weights to 4 bits. Does the floor of a full RTX 4090
       change? What does change, and what does a user gain who has the card
       to herself?
   :exlabel:`ex_lm_hw_accel-floor-by-hand`

1. [code] **The half-peak working set.** :numref:`subsec_hw-bytes` modeled a
   transfer of $n$ bytes as $t(n) = \alpha + n / \beta$, which reaches half
   of the peak bandwidth at $n_{1/2} = \alpha \beta$.
    1. Time `d2l.hw_copy_bench(n, 'copy', graph=False)` for $n$ from 4 KiB
       to 256 MiB on your GPU and fit $\alpha$ and $\beta$ to the sizes
       below the L2 edge. What is $n_{1/2}$?
    1. Repeat with `graph=True`. Which of the two parameters changes, and
       why?
    1. Below which tensor size does an elementwise operation in a framework
       spend more time on its launch than on its bytes?
   :exlabel:`ex_lm_hw_accel-half-peak`

1. [code] **Both directions.** The column `scaleup_gbs` of
   `d2l.chip_specs()` stores the link bandwidth as the vendor prints it.
    1. Check against :numref:`tab_gpu_specs` that the figures of the H100
       and B200 rows are sums over both directions, and compute the link
       bytes per FLOP of both chips for one direction.
    1. Under tensor parallelism the chips add their partial results at least
       once in every layer. For each sequence in a decode step, a chip then
       sends a vector of the model's width, 4,096 numbers in bf16 for
       Qwen3-8B. Estimate the bytes that one chip sends in one step for one
       sequence, and compare them with the bytes it reads from memory. Is
       such a step limited by the bandwidth of the link? What else about a
       link could limit it?
    1. For which rows of the table can you not decide from the source page
       whether the figure is a sum over both directions?
   :exlabel:`ex_lm_hw_accel-directions`

1. **Rates at the datasheet's clock.** The format table prints the SM clock
   at which each product ran, and the datasheet peaks assume 2.52 GHz.
    1. The text scaled the datasheet peaks of tf32 and fp32 to the clocks
       of their rows. Do the same for bf16, fp16 and fp8 and recompute the
       fractions. Which gaps shrink and which grow, and what happens to the
       gap between bf16 and fp16?
    1. For fp32, a third of what the clock allows is still missing. Propose
       a measurement that tells a kernel that leaves arithmetic units idle
       from one that waits for memory.
    1. Why is it wrong to scale the measured rates to 2.52 GHz and quote
       those instead?
   :exlabel:`ex_lm_hw_accel-clock`

1. [code] **The cache in numbers.**
    1. From the measured rates and latencies, compute the bytes in flight
       that keep DRAM and L2 at their bandwidth, and express both as 4-byte
       loads per SM.
    1. Predict the working set at which a copy leaves the L2 cache of your
       GPU (the `notes` column of the chip table gives the cache sizes of
       the chips it covers), and check the prediction with
       `d2l.hw_copy_bench` at a few sizes on each side.
    1. If your driver lets you read performance counters (ours needs
       administrator rights), run one read pass under Nsight Compute at a
       working set on each side of the edge, and compare the L2 hit rates it
       reports with the two plateaus.
   :exlabel:`ex_lm_hw_accel-cache`

1. **A chip from after this edition.** Choose an accelerator released after
   November 2026 and add a row for it from its datasheet alone.
    1. Which of the five numbers does the datasheet state, which are dense,
       and which are sums over directions or dies?
    1. Place the chip in the plane and compute its row of the floor table
       for Qwen3-8B.
    1. Which budget did its designers spend differently from the part it
       replaces, and for which workload?
   :exlabel:`ex_lm_hw_accel-new-chip`

<!-- slides -->

::: {.slide}
::: {.cover}
[Dive into Deep Learning · §22.1]{.kicker}

Accelerator Design<br>**area, power and edge · kinds of memory · ridge point · sweep time · the decode floor · one card measured**
:::
:::

::: {.slide title="Which Chip Decodes Qwen3-8B Fastest?"}
[The question]{.kicker}

One user, one token at a time. Every token reads all 16.4 GB of bf16 weights
once, so a token takes at least $W / \beta$.

@!accelerator-design-three-chips

::: {.d2l-note}
Nearly 5 times the FLOP/s gives less than twice the decoding rate: the rate
follows the bandwidth column. The SRAM chip is fastest, on at least 72 chips
of 3 µs each.
:::
:::

::: {.slide title="A Chip Is a Budget of Area, Power and Edge"}
[The idea]{.kicker}

Each datasheet number records how a designer spent one of three budgets.

| budget | limit | spent on | datasheet numbers it sets |
|---|---|---|---|
| die area | one reticle, about 858 mm² | matrix units, SRAM, PHYs, control | peak FLOP/s, cache sizes |
| power | watts per chip (250 to 1,400 W) and per rack | arithmetic and moving bytes | the clock a load can hold |
| package edge | bump pitch; dies per package | memory stacks, SerDes lanes | memory bandwidth and capacity, link bandwidth |

- Every mm² of cache computes nothing: the RTX 4090 has 88 MB of cache next
  to 24 GB of memory, and the H100's cache is a thousandth of its memory.
- The edge improves most slowly; the B200 doubles it with a second die.
:::

::: {.slide title="Kinds of Memory an Accelerator Can Use"}
[What goes on the edge]{.kicker}

None is best at everything. Each is best at one thing, and cost per GB falls
from the top row to the bottom.

| memory | bandwidth | capacity | best at |
|---|---|---|---|
| SRAM on the die | 80 TB/s per chip | 0.23 GB per chip | bandwidth without an edge |
| HBM | 1.6–23 TB/s per chip | 40–432 GB | bandwidth per mm of edge |
| GDDR | 1.0–1.8 TB/s per card | 24–32 GB | bandwidth from ordinary packages |
| LPDDR | up to 1 TB/s for two CPUs | — | capacity and bandwidth per watt |
| DDR | about 0.5 TB/s per socket | hundreds of GB | capacity per dollar, replaceable |
:::

::: {.slide title="HBM Wins by Wire Count, Not by Wire Speed"}
[Bandwidth = wires × rate per wire]{.kicker}

Up to HBM3e a stack has 1,024 data wires (HBM4: 2,048). Bandwidth over
stacks over 1,024 is the rate of one wire, which the output calls a pin.

@accelerator-design-hbm-stack

::: {.d2l-note}
RTX 4090 GDDR: 384 wires at 21 Gb/s. H100 HBM: 5,120 wires at 5.2 Gb/s.
From H100 to B200: 1.6 times from stacks, 1.5 times from the rate, and the
stacks needed the edge of a second die.
:::
:::

::: {.slide title="Five Datasheet Numbers, Three Ratios"}
[Reading a datasheet]{.kicker}

The numbers: peak rate $P$, memory bandwidth $\beta$, capacity $C$, and the
scale-up and scale-out link bandwidths. Their ratios say what a design favors.

| ratio | meaning | RTX 4090 | H100 |
|---|---|---|---|
| ridge point $R = P / \beta$ | FLOPs available per byte read | 164 FLOP/byte | 295 FLOP/byte |
| sweep time $C / \beta$ | time to read all of memory once | 23.8 ms | 23.9 ms |
| link bytes per FLOP | what a chip can tell its neighbors | PCIe, 32 GB/s each way: 1 byte per 5,200 FLOPs | NVLink, 450 GB/s each way: 1 byte per 2,200 FLOPs |

- An H100 reads seven bytes of its own memory in the time it sends one to a
  neighbor.
- GB over TB/s is milliseconds.
:::

::: {.slide title="Three Traps in a Datasheet"}
[Pitfalls]{.kicker}

- **Dense or sparse.** A rate "with sparsity" is twice the dense rate and
  assumes half of the weights are zero. The A100 prints 312 and 624 TFLOP/s
  side by side.
- **Both directions.** A link is stated as the sum of both directions: the
  900 GB/s of the H100's NVLink is 450 GB/s each way.
- **Several dies.** Memory bandwidth is the sum over the dies. Each die reads
  its own stacks at its share, and its neighbor's only through the link
  between the dies.

::: {.d2l-note .warn}
Mixing dense and sparse figures is the commonest error. Where a page states
nothing, leave the cell empty: the page we cite for the Groq LPU has no
FLOP/s figure.
:::
:::

::: {.slide title="The Design Plane: Ridge Point against Sweep Time"}
[Every chip at once]{.kicker}

::: {.cols .vc}
::: {.col}
- **Up:** more FLOPs per byte read, for training and prefill.
- **Left:** a shorter sweep, for decoding.
- **Marker area:** memory capacity.
- Every part with off-chip memory: 15 to 39 ms. SRAM-only parts: 2 to 3 µs,
  in the strip below.

::: {.d2l-note}
Nothing here was measured. The position of a chip is a fact about its
datasheet.
:::
:::

::: {.col .fig .big}
@!accelerator-design-ratios-plane
:::
:::
:::

::: {.slide title="A Full Card Completes One Step per Sweep"}
[The sweep-time floor]{.kicker}

One step for $b$ sequences of $L$ tokens reads the weights once and every
sequence's cache, $k_\textrm{KV}$ bytes per token:

$$t_\textrm{step} \;\ge\; \frac{W + b L k_\textrm{KV}}{\beta}$$

The same bytes must fit, $W + b L k_\textrm{KV} \le C$, and an operator adds
sequences until the card is full:

$$t_\textrm{step} \;\ge\; \frac{C}{\beta}$$

::: {.d2l-note .rule}
Model, batch and context drop out. A100 PCIe 40 GB: 40 GB at 1.555 TB/s is
25.7 ms per step, at most 39 tokens per second per user at one token per
step.
:::
:::

::: {.slide title="More Chips Do Not Lower the Floor"}
[Tensor parallelism]{.kicker}

- $c$ chips hold slices of every weight matrix: $cC$ bytes, read at $c\beta$.
- $cC / (c\beta) = C / \beta$: eight A100s sweep eight times the memory at
  eight times the bandwidth and arrive at the same 26 ms.
- More chips serve more users or a larger model, and smaller weights leave
  room for more sequences. Neither serves a user faster: a full card reads
  $C$ bytes per step.

| remedy | example | effect |
|---|---|---|
| a chip with a shorter sweep | SRAM on the die | lower floor |
| memory left empty | Qwen3-8B alone on an H100: at least 4.9 ms | lower floor |
| a model that skips weights | a mixture of experts | lower floor |
| several tokens per step | speculative decoding | same floor, more tokens per sweep |
:::

::: {.slide title="The Floor across Chips: Qwen3-8B, 8,192 Tokens"}
[Fifteen chips at 90% of memory]{.kicker}

The batch that fits runs from 4 to 308 sequences, a factor of almost 80. The
time per step differs by less than 3: from 2020 to 2026, bandwidth grew
about as fast as capacity.

| chip | sweep (ms) | $b_\textrm{max}$ | floor (ms) | tokens/s per user |
|---|---|---|---|---|
| R200 (Rubin) | 15.0 | 201 | 13.5 | 74.1 |
| RTX 5090 | 17.9 | 10 | 15.9 | 63.0 |
| MI455X | 18.5 | 308 | 16.7 | 60.0 |
| RTX 4090 | 23.8 | 4 | 21.0 | 47.5 |
| H100 SXM | 23.9 | 46 | 21.5 | 46.6 |
| A100 PCIe 40 GB | 25.7 | 16 | 23.0 | 43.5 |
| A100 SXM 80 GB | 39.2 | 46 | 35.3 | 28.3 |
:::

::: {.slide title="SRAM-Only Chips: a Microsecond Sweep, Many Chips"}
[The opposite choice]{.kicker}

A model of $W$ bytes occupies $N_c = \lceil W / (\eta S_c) \rceil$ chips of
$S_c$ bytes, and a token costs $N_c\, t_\textrm{stage}$ chip-seconds.

@accelerator-design-sram-chips

::: {.d2l-note}
$\eta = 0.8$ is our assumption. 767 chips and their links, for a model whose
weights fit the memory of one B200.
:::
:::

::: {.slide title="Measuring One Chip: the Protocol"}
[From datasheet to measurement]{.kicker}

- Warm up, time on the GPU, keep the median. Three processes: report the
  median of medians; their spread is the noise a difference must exceed.
- Tables show a recorded run; each cell adds a live check on your GPU. Here
  it reads up to 8%, and another RTX 4090 answers 10% more slowly from L2.
- The clock is not fixed: record clock and power with every rate.

@!accelerator-design-fingerprint
:::

::: {.slide title="Memory Bandwidth: DRAM at 94%, L2 at Five Times"}
[Memory]{.kicker}

::: {.cols .vc}
::: {.col}
- **DRAM read**, 1 to 4 GiB: 950 GB/s, 94% of the 1,008 GB/s datasheet.
- **Copy:** 920 GB/s, read and write both counted.
- **L2**, 4 to 64 MiB: 5,000 GB/s, five times DRAM.
- The copy leaves L2 one step early: source and destination must both fit.
:::

::: {.col .fig .big}
@!accelerator-design-ladder[out=2]
:::
:::
:::

::: {.slide title="Arithmetic by Format: bf16 at 97%, fp8 at 99%"}
[Arithmetic]{.kicker}

One product of two 8,192 by 8,192 matrices in each format, with the clock and
power at which it ran.

@!accelerator-design-dtype-ladder

::: {.d2l-note}
fp8 runs at twice the bf16 rate. On one large product, this card delivers
its datasheet, give or take a few percent. There is no 4-bit row: this card
has no 4-bit tensor cores, and Blackwell cards do.
:::
:::

::: {.slide title="A Rate without Its Clock Is Half a Measurement"}
[Reading the clock column]{.kicker}

A datasheet peak is a rate at one clock, here 2.52 GHz. The card chooses its
clock by the load.

| format | of datasheet | clock and power | reading |
|---|---|---|---|
| tf32 | 106% | 2.73 GHz | the peak scales to 108% at this clock |
| fp32 | 55% | 2.07 GHz, 464 W | at the 450 W limit; the clock allows 82%, the rest is open |
| bf16 | 97% | 2.58 GHz | the reference for fp16 |
| fp16 | 89% | 2.49 GHz | another library kernel at a lower clock: 5 of the 8 points; the rest not measured |
:::

::: {.slide title="L1 Loads and the Latency of Each Level"}
[On-chip memory]{.kicker}

::: {.cols .vc}
::: {.col}
- **L1:** 36 TB/s, 86% of the bound of 43 TB/s (128 SMs, 128 bytes per
  clock, 2.6 GHz).
- **One thread chasing pointers:** 17 ns in L1, 98 ns in L2, 220 ns in DRAM.
- 4 bytes per 220 ns is 18 MB/s; streaming is 950 GB/s. The factor of
  50,000 is loads in flight, about 210 KB.
:::

::: {.col .fig .big}
@!accelerator-design-smem-latency[out=2]
:::
:::
:::

::: {.slide title="Datasheet and Measurement on One RTX 4090"}
[The calibration]{.kicker}

The datasheet is the design, and the measurement is the calibration.

@!accelerator-design-datasheet-vs-measured

::: {.d2l-note}
No vendor states an L2 rate, and the L1 reference is a computed bound. The
caches that the datasheet omits are worth 5 and about 40 times the DRAM rate.
:::
:::

::: {.slide title="Pending: the Same Measurements on an A100"}
[A prediction to check]{.kicker}

Not run yet. One run of these microbenchmarks on one A100 PCIe 40 GB settles
every row, and no RTX 4090 number stands in for an A100's.

| quantity | datasheet | prediction |
|---|---|---|
| streaming read | 1,555 GB/s | at least 85% of it: 1,320 GB/s or more |
| reads from L2 | 40 MB of L2 in two partitions | a multiple of the DRAM rate; the plateau ends between 20 and 40 MB |
| bf16, tf32, fp32 | 312, 156, 19.5 TFLOP/s | the run measures the fractions |
| fp8 | no tensor cores | no row |
:::

::: {.slide title="Check: Floors, Chip Counts and Bytes in Flight"}
[Check]{.kicker}

1. A model fills an 80 GB card that reads 2.039 TB/s. How many tokens per
   second can one user get? And on eight such cards?
2. How many chips of 0.23 GB hold 16.4 GB of weights at $\eta = 0.8$?
3. A card streams 950 GB/s and answers one dependent load in 220 ns. How
   many bytes are in flight while it streams?

::: {.fragment .fade-up}
::: {.d2l-note}
**Answers.** (1) $80 / 2.039 = 39.2$ ms per step, so 25.5 tokens per second
at one token per step, on one card or on eight.
(2) $16.4 / (0.8 \cdot 0.23) = 89.1$, so 90 chips.
(3) About 210 KB.
:::
:::
:::

::: {.slide title="Summary: What a Datasheet Says and What It Omits"}
[Takeaways]{.kicker}

| question | answer | numbers |
|---|---|---|
| What is a chip? | a budget of area, power and edge | 858 mm² per reticle; 1,024 wires per HBM stack |
| Where does a part sit? | ridge $P / \beta$, sweep $C / \beta$, link bytes per FLOP | 117–313 FLOP/byte; 15–39 ms |
| How fast does a full chip decode? | one step per sweep, at any batch, on any number of chips | 28–74 tokens/s per user at one token per step |
| What do SRAM-only chips change? | microsecond sweeps, many chips | 90 and 767 chips |
| Does a card deliver its datasheet? | on one large operation, yes | 94% read, 97% bf16, 99% fp8 |
| What does the datasheet omit? | the caches | L2 5 times, L1 about 40 times DRAM |
:::
