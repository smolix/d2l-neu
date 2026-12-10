# Memory and Storage Tiers
:label:`sec_lm_memory_tiers`

Every model that we have run in this book lived in GPU memory. A call to
`.to(device)` moved its weights there, and from then on everything that a
step touched was in the same place: the weights, the gradients, the state
of the optimizer, the activations and, in serving, the key–value cache. We
never had to defend this arrangement, because everything fit. At the end of
:numref:`sec_lm_workload_hardware` it stopped fitting. The training state
of Qwen3-8B, an open model with 8.2 billion parameters, came to several
times the memory of the card that was to hold it.

A computer has other places for bytes. The host has more memory than its
GPUs, its drives hold several times more again, and behind the network lies
storage without a practical limit. Each of these places is larger and
cheaper than the one before it, and slower and farther away. We call them
*tiers*. Programmers moved data between tiers by hand until the early
1960s. Then the Atlas machine in Manchester began to shuffle pages between
its core memory and a magnetic drum on its own, and let its programs
believe that all of it was memory. Your laptop still plays that trick. It
works because most programs touch most of their bytes rarely.

A training step is not such a program. It reads every weight and rewrites
the whole state of the optimizer, step after step, and a GPU that waits for
bytes computes nothing. Which bytes of a workload may live one tier down
without stalling the GPU, and which may not? The idea of this section is the
roofline of :numref:`sec_perf_model`, used once more: a byte may live across
a link if the GPU has enough arithmetic to do while the byte is on its way.
This one comparison will decide three cases for us: whether the state of an
optimizer may live in host memory, whether the weights of a chat server
may, and where a conversation that waits for its user may park its cache. A
second and simpler rule will say how large the files of a dataset should
be.

To make the comparison we need the rate and the latency of every tier,
and a datasheet gives only ceilings. Most of this section therefore
measures: the link between a GPU and host memory, host memory itself, the
drives, and an object store on the far side of the internet. Then we
place each kind of state and test the most interesting placement, an
optimizer that lives in host memory, on a training run.

```{.python .input #memory-tiers-imports}
%%tab pytorch
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

```{.python .input #memory-tiers-extras}
%%tab pytorch
import pandas as pd
```

Let us first put numbers on the problem. The cell computes the training
state of Qwen3-8B in the mixed-precision recipe of
:numref:`subsec_lm_hw_cards`, which holds 16 bytes per parameter: weights
and gradients in bf16, and master weights and the two moments of AdamW in
fp32. It sets the result beside the memory of the GPUs and of the host. The
first line is arithmetic on a configuration. The other two count the cards
and the memory of the machine that runs the cell. For the outputs printed
in this book that machine is *the box*, as this chapter calls the server on
which the book is built: four RTX 4090 cards in PCIe slots
(:numref:`fig_pcie_topology`).

```{.python .input #memory-tiers-opening}
%%tab pytorch
specs = d2l.chip_specs()
chip = specs.loc['RTX 4090']
cfg_8b = d2l.hw_config('Qwen/Qwen3-8B')
train = d2l.TrainStepModel(cfg_8b, chip, recipe='mixed16')
state = train.state['mixed16'] * train.N  # bytes held per parameter x N
n_cards, host = d2l.host_gpu_count(), d2l.host_memory_bytes()
print(f'Qwen3-8B training state, mixed precision: {state / 1e9:.0f} GB')
print(f'GPU memory: {chip.mem_gb:.0f} GB per card, '
      f'{n_cards * chip.mem_gb:.0f} GB on this machine\'s {n_cards} cards')
print(f'host memory: {host / 2**30:.0f} GiB, {host / state:.1f} times the '
      f'state')
```

The state is 131 GB. A card holds 24 GB and the four together 96, so the
state fits neither one card nor all four. Host memory would hold it twice.
Whether host memory is a place where an optimizer can live depends on how
fast its bytes reach the GPU, and to judge that we have to know the tiers.

The measurements that follow are many, and it helps to know in advance
which of their numbers will do the work. There are three. The rate of the
link between a GPU and host memory comes first, since every byte that lives
outside a card has to cross that link. The rate of host memory itself sets
the pace of a CPU that works on such bytes. And the latencies and rates of
drives and object stores decide what may be parked or stored there.

## A Ladder of Tiers
:label:`subsec_lm_hw_tier_ladder`

:numref:`subsec_hw-bytes` ranked the data paths of one GPU on two ladders,
one for bandwidth (:numref:`fig_bandwidth_ladder`) and one for latency
(:numref:`fig_latency_ladder`), and explained their steps by one rule: each
step away from the chip leaves fewer wires. We take the ladders as given
and lengthen them. Downward they continue past the drive to the file
systems that a cluster shares, to object stores and to hard disks. Sideways
they gain two kinds of memory that take the place of host memory in other
machines: the LPDDR5X memory of NVIDIA's Grace processors, and memory
attached over CXL, a protocol that carries memory traffic on the wires of
PCIe. `tier_table` loads one row per tier. Every row was transcribed from a
datasheet or a publication, and the table's file keeps the source and the
date of retrieval beside it.

```{.python .input #memory-tiers-tier-table}
%%tab pytorch
tiers = d2l.tier_table()
```

Read the first column downward. From the memory of a data-center GPU to
host memory, from there to the PCIe link, to a drive and to a hard disk,
each step costs a factor of 6 to 15 in bandwidth. The capacity column runs
the other way: 96 GB in the four cards of the box, 256 GB in its host
memory, 2 TB on its drives and 44 PB in the largest file system of the
table. (The opening cell printed 252 for host memory, which is what the
operating system leaves to programs.) The last column ranks the cost of a
byte from 9, the most expensive, down to 1. It is a rank and not a price.

Now the second column. Latency grows much faster than bandwidth falls. Host
memory answers in 90 ns and a drive in 50 µs, a factor of more than 500,
where their bandwidths differ by 50. An object store answers after 60 ms,
the round trip of a wide-area network, and that is more than half a million
times the latency of host memory. The lower a tier, the more of a transfer
is fixed cost, and the larger a transfer has to be before the bandwidth
column means anything. We shall turn this remark into a rule once we have
measured the tiers.

A few things should be said about the table. Its rows do not describe one
machine: the first three belong to a server with eight A100 cards, and the
rows for GDDR memory, host memory, the host link and the drive belong to the
box. Its latencies are typical values for each kind of device and not
measurements of ours. A dash means that no vendor states the number. The
parallel file system is 3FS, the file system of the Fire-Flyer cluster
:cite:`An.Bi.Chen.ea.2024`, in the read benchmark that was published with
its code :cite:`DeepSeek-AI.2025b`: the read rate of 180 storage servers
divided by the roughly 500 machines that read from them. This is how a
shared file system comes to deliver more to each machine than a local drive
does.

Three rows are there for orientation only. The LPDDR5X row is a board with
two Grace processors, and the CXL and hard-disk rows come from
specifications. We own none of these devices, and no argument below rests
on them.

### The Host Link
:label:`subsec_lm_hw_host_link`

The step of the ladder that matters most to us lies between the GPU and
host memory. On the box it is a PCIe link of the fourth generation with 16
lanes. A lane carries 16 gigabits per second in each direction, and 128 of
every 130 bits on the wire are data, which makes
$16 \times 16 \times 128/130 / 8 = 31.5$ GB/s per direction. That is the
table's row, and it is a ceiling.

How much of it a copy gets depends first on the host buffer. As
:numref:`subsec_hw-cpu` explained, the copy engines of a GPU read host
memory directly only if its pages are *pinned*, that is, locked in place by
the operating system. A copy from ordinary *pageable* memory makes a
detour: the driver first copies the bytes into a pinned buffer of its own.
`hw_h2d_bench` times one such case. It allocates a host buffer, pinned or
pageable, and a buffer on the GPU, and runs copies back to back between two
CUDA events, enough of them to last a few milliseconds. A pinned copy is
queued and the call returns at once, while a pageable copy blocks its
caller. The direction is `h2d`, from host to device, or `d2h`.

```{.python .input #memory-tiers-h2d-bench}
%%tab pytorch
def hw_h2d_bench(nbytes, pinned=True, direction='h2d', numa=None,  #@save
                 device=None, repeats=10, huge_pages=False):
    """Milliseconds per copy (median and MAD over repeats) and GB/s of
    nbytes between host memory, pinned or pageable, and GPU memory: host to
    device ('h2d') or back ('d2h'). CUDA events bracket enough back-to-back
    copies for a few milliseconds; a pageable copy blocks the host, a
    pinned one is queued. The host buffer lives on NUMA node numa if given,
    in 2 MiB pages if huge_pages."""
    host, gpu = d2l._copy_buffers(nbytes, pinned, numa, device, huge_pages)
    src, dst = (host, gpu) if direction == 'h2d' else (gpu, host)
    copies = d2l._copies_per_timing(nbytes)
    start, stop = (torch.cuda.Event(enable_timing=True) for _ in range(2))
    ms = []
    with torch.cuda.device(gpu.device):
        for _ in range(repeats + 1):  # the first round warms up
            start.record()
            for _ in range(copies):
                dst.copy_(src, non_blocking=pinned)
            stop.record()
            stop.synchronize()
            ms.append(start.elapsed_time(stop) / copies)
    med, mad = d2l._hw_stats(ms[1:])
    return dict(ms=med, mad=mad, gbs=nbytes / med / 1e6)
```

A copy also has a fixed cost: a call into the driver, a command for the
copy engine, an event that signals the end. :numref:`subsec_hw-bytes` gave
the model for this. A transfer of $s$ bytes takes

$$
t(s) = \alpha + \frac{s}{\beta},
$$

a latency $\alpha$ plus the bytes divided by a bandwidth $\beta$. The model
is linear in $\alpha$ and in $1/\beta$, so least squares fits it in closed
form. `fit_alpha_beta` does this with weights $1/t^2$, which turn the
squared errors into relative ones. Our copies will range from 4 KiB to 1
GiB and their times over four orders of magnitude, and without the weights
the few largest copies would decide the fit alone. The function also
returns the covariance of the two parameters. Every section of this chapter
that fits a latency and a bandwidth uses this one function, and
:numref:`subsec_lm_hw_calibrate` already did. For the host link itself we
shall ask less of it than of the drives and the object store. It will give
us the latency $\alpha$. The large copies turn out not to lie on one line,
and their rate is better read off the plot.

```{.python .input #memory-tiers-fit-alpha-beta}
%%tab pytorch
def fit_alpha_beta(sizes, times, weights=None):  #@save
    """Fit t = alpha + s / beta to transfer times (seconds) at sizes
    (bytes) by weighted least squares, weights 1 / t^2 by default (each
    point's relative error counts alike). Returns (alpha, beta, cov) with
    alpha in seconds, beta in bytes per second and cov the 2 x 2
    covariance of (alpha, beta)."""
    s = np.asarray(sizes, dtype=float)
    t = np.asarray(times, dtype=float)
    w = 1 / t**2 if weights is None else np.asarray(weights, dtype=float)
    X = np.stack([np.ones_like(s), s], axis=1)  # columns: alpha, 1 / beta
    XtW = X.T * w
    A = np.linalg.inv(XtW @ X)
    alpha, g = A @ (XtW @ t)
    r = t - X @ np.array([alpha, g])
    dof = max(len(t) - 2, 1)
    cov_ag = A * (w @ r**2) / dof
    J = np.array([[1.0, 0.0], [0.0, -1 / g**2]])  # d(alpha, beta)/d(alpha, g)
    return float(alpha), float(1 / g), J @ cov_ag @ J.T
```

Now the sweep: copies of 4 KiB to 1 GiB in factors of two, in both
directions, for three kinds of host buffer. Besides pinned and pageable
memory there is a pinned buffer made of pages of 2 MiB. An ordinary buffer
consists of pages of 4 KiB, and Linux can back a buffer with *huge pages*
that are five hundred times larger. Why we tried this will become clear
from the result. The plot and the printed lines show a recorded run on the
box, as everywhere in this chapter, and the first line is the live check: a
few points measured again on your GPU. They show how far your machine is
from ours, and we conclude nothing else from them
(:numref:`subsec_lm_hw_measure`).

Three precautions went into the recorded run. Whoever measures another
machine will need each of them.

The copies must be large. A small copy costs its latency and tells us
nothing about the wires, so a sweep that stops at a few megabytes reports
too low a rate. `fit_h2d` takes $\alpha$ from the copies of up to 1 MiB,
and as $\beta$ it reports the median rate of the copies of 256 MiB and
more, together with the range over those copies.

The link must be awake. An idle PCIe link saves power by falling back to
the rate of the first generation, so the sweep reads the state of the link
once at rest and once under load.

And the host buffer must be at rest in memory. This one surprised us. A
buffer that the CPU has just filled copies to the GPU more slowly than the
same buffer a moment later: at 16 MiB we measured 18 GB/s against 26. The
bytes that the cores have just written are still in their caches, most of
them in the large cache that each group of four cores shares, and they are
marked there as modified. The copy engine's reads have to be answered from
these caches, which takes longer than an answer from memory. The sweep
therefore writes a large scratch array after it has filled a buffer, which
pushes the buffer out of the caches, and what it reports is the rate for
data at rest. A data loader that fills a pinned buffer and ships it at once
works in the slower case.

```{.python .input #memory-tiers-host-link}
%%tab pytorch
h2d = d2l.hw_h2d_sweep(sizes=2**np.arange(12, 31),
                       modes=('pinned', 'pinned-2M', 'pageable'),
                       directions=('h2d', 'd2h'))
links = d2l.fit_h2d(h2d, alpha_below=2**20, plateau_from=2**28)
beta_pinned = links.loc[('pinned', 'h2d'), 'beta']  # bytes/s, the plateau
d2l.plot_h2d(h2d, links, pcie_gen=4, lanes=16)
assert links.loc[('pageable', 'h2d'), 'beta'] < beta_pinned  # staging costs
```

Begin with the shape of the curves. Each starts near zero and climbs in
proportion to the size of the copy. A small copy costs its fixed time and
little else, which the fit puts at about 5 µs for a pinned buffer and 9 µs
for a pageable one. From about a megabyte on the pinned curves are flat,
or nearly so: the blue ones have steps at their right end, to which we
shall come in a moment. For the ordinary pinned buffer `fit_h2d` reports a
plateau of 25 GB/s from host to device, with a range of 24 to 26 over the
largest copies. That is 79% of what the wires carry, and it is the rate
with which the rest of this section computes. The last line confirms that
the link ran at its full rate while we measured. At rest it had fallen back
to the first generation, whose lanes are slower by a factor of eight. A
tool that inspects an idle link describes a machine that seems to be
broken.

Where is the missing fifth? It is the protocol, as a short estimate shows.
PCIe moves data in packets, and the payload of a packet is limited to a
size that the two ends negotiate, commonly 128 or 256 bytes. (The setting
of the box cannot be read without administrator rights, so the payload is
an assumption here.) When a GPU reads host memory, the data come back in
packets that carry 20 bytes besides their payload: a header of 12 bytes and
8 bytes of framing, sequence number and checksum. Packets that write to
host memory have a longer header and carry 24. With 20 bytes of overhead,
payloads of 256 bytes leave $256/276 = 93\%$ of the line rate for data, and
payloads of 128 bytes leave 86%.

Acknowledgments and flow-control packets travel on the same wires. A study
that modeled and measured PCIe for network cards puts their share at 8 to
10% of the link :cite:`Neugebauer.Antichi.Zazo.ea.2018`. If we take a
tenth, the estimate allows 26 GB/s with payloads of 256 bytes and a little
under 25 with payloads of 128. The buffer in 2 MiB pages reaches 26 GB/s in
both directions, 84% of the line rate. The link delivers what its protocol
allows, as far as an estimate with an assumed payload can tell. The missing
fifth was never ours to have.

The size of the pages matters where one would not look for it. Up to 32 MiB
the ordinary pinned buffer, in pages of 4 KiB, copies as fast as the buffer
in huge pages. Above that its rate depends on the buffer: it sits on one of
several levels between 23 and 26 GB/s, and for the largest copies from
device to host it falls to 20 GB/s, 65% of the line rate. A level belongs
to an allocation and not to a size. The same buffer copies at the same rate
every time, and another buffer of the same size may get another level. With
pages of 2 MiB both directions hold 26 GB/s at every size above a megabyte.

What is the cause? It cannot be the number of pages alone, since a copy of
32 MiB spans eight thousand small pages and still runs at the full rate. A
plausible cause is the way in which the pages of an allocation lie in
physical memory. On this machine every address that a device uses passes
through a translation unit of the CPU, the IOMMU, and the work of
translating may well depend on that layout. We could not confirm this
without administrator rights, so it remains a conjecture. What is measured
is that a buffer in huge pages copies at a steady rate, the highest that we
saw. The levels are also why `fit_h2d` does not put one line through all
the points: such a line would pass between the levels and report a rate
that belongs to none of them.

Pageable memory, finally, reaches 15 GB/s from host to device, 48% of the
line rate and three fifths of the pinned rate, and less in the other
direction. That is the cost of the driver's extra copy, which also occupies
a CPU core while it runs. The assertion in the cell records the order. A
plain `.to(device)` on an ordinary tensor is the solid orange curve, and a
benchmark that uses only pinned buffers flatters every program that does
not. The single copy that we timed in :numref:`subsec_hw-cpu` read about 23
GB/s for pinned memory, from a buffer that had just been written.

One card is not the machine. A server trains with all of its GPUs at once,
and if each keeps state in host memory, all of their links carry traffic at
the same time. Do four cards get four times the rate of one? The processor
of the box, an EPYC 7502, has 128 PCIe lanes, enough for eight such links,
so the wires are there. But the four links do not end in four independent
places. :numref:`fig_pcie_topology` showed two *host bridges*, the points at
which PCIe attaches to the CPU, with two cards behind each, and every byte
comes out of the same host memory. The next cell reports copies of 256 MiB
on one card, on two cards behind one bridge, on two cards behind different
bridges, and on all four, each as a total rate. The measurement needs every
card of the machine, so the cell shows the recorded run and repeats only the
single card. As a cross-check it adds `nvbandwidth`, a tool of NVIDIA's that
drives the copy engines of each card without PyTorch.

The second call of the cell measures host memory itself, with three
operations on arrays of 2 GiB, far larger than the caches of the CPU: a sum
that reads one array, a copy, and the *triad* $a = b + 3c$, which reads two
arrays and writes a third. These are the operations of STREAM, the program
by which memory bandwidth has been reported for three decades
:cite:`McCalpin.1995`. Our version runs them as tensor operations, and the
output calls it the torch bench, since the name STREAM belongs to the
original program. We count bytes as STREAM does: for each operation, the
bytes of the arrays that it reads and writes.

```{.python .input #memory-tiers-four-cards}
%%tab pytorch
agg = d2l.hw_h2d_concurrent('box')
dram = d2l.hw_host_mem_bench(threads=(8, 16, 32))  # read, copy, triad
```

The answer is no. Four cards together receive 71 GB/s, 68% of four times
the 26 GB/s that one card receives when this cell times it alone. The two
lines in between say where the rest is lost. Two cards behind different
bridges receive 50 GB/s, 96% of twice one card, so they hardly notice each
other. Two cards behind the same bridge receive 36 GB/s, 69%. The loss
occurs between cards that share a bridge, and all four cards receive twice
the rate of such a pair, to within 2%. Something that the cards behind a
host bridge have in common limits them to about 36 GB/s together. We cannot
look inside a bridge, so we name the limit by its place, as the output
does. From the cards to the host the totals are lower still: 27 GB/s for
the pair behind one bridge and 52 for all four.

Host memory is not what holds the copies back. A sum over one array reads
it at 124 GB/s, far more than the 71 that four cards draw. So the question
has a definite answer on this machine. The host bridges bind, and neither
the links nor the memory do. The number to keep is that a second card
behind the same bridge adds 10 GB/s and not 26.

`nvbandwidth` reports 25 GB/s from host to device and 21 back for a card on
its own, in agreement with the plateaus of our sweep, 25 and 20. The
benchmark in PyTorch thus measures the hardware and not itself. The single
card of this cell copies back to the host at 25 GB/s, where the sweep found
20: another buffer, another level. The rate of a copy from an ordinary
pinned buffer is good to about a fifth, on this machine at least.

The last lines concern host memory as a tier of its own. Eight channels of
DDR4 memory at 3,200 megatransfers per second could carry $8 \times 25.6 =
204.8$ GB/s. The sum reaches 124 GB/s, 60% of that. The triad reaches 90
GB/s and the copy 82, and both numbers leave out bytes that move.

Before a core writes into a cache line, it first reads the line from
memory, although every byte of it is about to be overwritten. With this
*write-allocate* read the triad moves 16 bytes per element where STREAM
counts 12, which makes 120 GB/s, and the copy moves 12 where STREAM counts
8, which again makes about 120. Three operations give one answer: this
memory moves about 120 GB/s, three fifths of what its channels could carry.
The original STREAM program, compiled and run on the box, agrees: its triad
reaches about 90 GB/s, and its copy, which the compiler turns into stores
that skip the write-allocate read, about 120. Why two fifths of the
channels' rate are missing we have not measured. We shall meet the rate of
the triad again. It is the pace at which a CPU works through arrays that do
not fit its caches, and an optimizer that runs on a CPU does little else.

One practical remark: the threads of such a benchmark have to be bound to
cores, one thread per core. Left to the scheduler, ours gave two different
rates on different launches, depending on where the threads had landed.

### Drives and Object Stores
:label:`subsec_lm_hw_storage`

Below host memory the tiers stop being memory. They matter to us twice
over, as places where a cache may wait for its conversation and as the home
of datasets. A drive is asked for a block and answers after a while, and
what it delivers depends on how it is asked. The tool for asking is `fio`,
the customary benchmark for storage, and three rules make its numbers mean
something.

First, the reads have to bypass the *page cache*. Linux keeps the contents
of recently read files in spare host memory, so a second read of the same
file measures memory and not the drive. All our reads use the flag
`O_DIRECT`, which goes around the cache and needs no administrator rights.
Second, the file must have been written before it is read, because a drive
answers reads of blocks that were never written without touching its flash
cells. Third, one number is not enough. A read has a *block size*, and
there may be one request outstanding or many. The number of outstanding
requests is the *queue depth*.

The recorded sweep reads a file of 16 GiB in blocks of 4 KiB to 4 MiB, in
order and at random offsets, once with a single request outstanding and
once with four jobs that each keep 64 requests outstanding. Every point is
the median of three runs. The box has two NVMe drives of 2 TB that mirror
each other (RAID 1), and the datasheet of a drive promises 4.12 GB/s for
sequential reads. The live check reads a scratch file of 2 GiB at two of
the points. It is skipped when `fio` is not installed or when the disk is
nearly full.

```{.python .input #memory-tiers-nvme}
%%tab pytorch
fio = d2l.hw_fio_sweep('box')
```

The two solid curves, with many requests outstanding, lie on top of each
other: at depth it makes no difference to these drives whether blocks are
read in order or at random. Both rise in proportion to the block size and
then turn flat. On the rising part the drives are limited by the number of
reads that they complete, 333,000 per second for blocks of 4 KiB. On the
flat part they are limited by bytes, 7.3 GB/s. The two limits meet where
the block size equals the bandwidth divided by the reads per second, at
about 22 KB, which the dotted line marks. Larger blocks get the bandwidth.
Smaller ones get a share of it in proportion to their size.

The dashed curves are the same drives asked one question at a time. They
lie an order of magnitude lower for small blocks, and even with blocks of 4
MiB they stay below half of the rate at depth. A flash drive serves many
requests in parallel, and a drive that is asked one question at a time
answers one question at a time. "NVMe is fast" is a statement about large
reads at depth. Without those two conditions it says very little.

One number is particular to the box. Its best rate, 7.3 GB/s, is more than
a single drive delivers by its datasheet. The two drives are mirrors, so
both hold every byte and the system reads from both: `fio` reports that the
less busy drive served 47% of the bytes. Against two drives the measured
rate is 88% of the datasheet. A mirror doubles reads and nothing else,
since every write goes to both drives.

The lowest tier that we can measure is an object store. An object store
serves a file, or a range of its bytes, in answer to an HTTP request. Ours
is the bucket from which this book's datasets are downloaded, reached over
the public internet as any reader reaches it. The probe asks for ranges of
64 KiB to 64 MiB of one file, one request at a time and each on a
connection of its own, as a loader does that opens every shard afresh. Then
it asks for eight ranges at the same time.

```{.python .input #memory-tiers-object-store}
%%tab pytorch
obj = d2l.hw_object_store('box')
```

The first byte arrives after 81 ms, and the fit puts the fixed cost
$\alpha$ at 97 ms. Before any data can flow, a name has to be resolved, a
connection opened and encrypted, and a request answered. These are three
round trips or more, so a single round trip to the nearest server of the
bucket is shorter than the 60 ms of the tier table, which is a typical
figure for a wide-area path. After that a single stream delivers 83 MB/s.
These numbers belong to one hour on one path through the network. The live
check on the same machine differed from the recorded run by tens of
percent, and a tenth of a second and somewhat under 100 MB/s is all that
they support.

Eight streams together delivered 95 MB/s, hardly more than one. That is not
what one expects. Loaders that read from object stores keep many requests
in flight on the understanding that the streams add up, and here they do
not. The simplest account is that one stream already fills most of our
connection to the internet, which leaves little for seven more. We have not
tested it. What parallel requests should gain in any case is the waiting:
eight first bytes that are awaited together cost one latency, not eight.

We can now put the box on the ladders. `tier_measurements` collects one
bandwidth and one latency per tier from the results above and adds the
GPU's own tiers from the recorded run of
:numref:`sec_lm_accelerator_design`. `plot_tiers` draws them as dots over
the bars of the tier table. It returns the rows for which a datasheet
states the very quantity that we measured.

```{.python .input #memory-tiers-tiers-measured}
%%tab pytorch
measured = d2l.tier_measurements(links, agg, dram, fio, obj)
compare = d2l.plot_tiers(tiers, measured)  # datasheet bars, measured dots
d2l.show_table(compare, digits={'datasheet': 1, 'measured': 1,
                                'fraction': 2})
within = compare.fraction >= 0.8  # M8: within 20% of the datasheet
assert within.tolist() == [True, False, False, True]  # GDDR, DRAM, link, NVMe
```

The left panel is :numref:`fig_bandwidth_ladder` with the lower steps added
and one machine marked on it, over more than five orders of magnitude from
the shared memory of the GPU to a stream from the object store. The right
panel does the same for latency, from nanoseconds to a tenth of a second.
There every dot lies to the right of its bar: a bar is the typical latency
of one access, and a dot includes whatever our way of asking adds to it. A
bar without a dot is a device that we do not own. The four host links
together are drawn against four times the ceiling of one.

Now compare each dot with its datasheet in the table. GPU memory reaches
0.94 and the mirrored drives reach 0.88. The host link reaches 0.79 and
host memory 0.60. The assertion in the cell fixes this outcome: two tiers
within a fifth of their datasheets, and two farther off. We can explain the
link's shortfall and not the memory's. The consequence is the one that
:numref:`subsec_lm_hw_measure` drew for the chip: a datasheet bandwidth is
a ceiling, and the share of it that a machine delivers has to be measured
tier by tier. From here on we compute with the measured rates.

One question about the lower tiers is still open: how large must a read be
before it sees the bandwidth? The model answers in one line. A read of $s$
bytes takes $\alpha + s/\beta$, so its average rate is
$s / (\alpha + s/\beta)$, and as a fraction of $\beta$ this is

$$
\eta(s) = \frac{s}{\alpha\beta + s}.
$$
:eqlabel:`eq_lm_hw_shard_eff`

The product $\alpha\beta$ is a size, the number of bytes that the tier
could have delivered during its own latency. A read of that size gets half
of the bandwidth; it is the $n_{1/2}$ of :numref:`subsec_hw-bytes`. Half is
a poor target. Solving $\eta(s) = 0.9$ gives

$$
s_{90} = 9\,\alpha\beta,
$$

so a read has to be nine times the half-bandwidth size to get nine tenths
of the rate. Take the object store in round numbers. With $\alpha = 0.1$ s
and $\beta = 80$ MB/s the product is 8 MB. An object of 8 MB then arrives
at 40 MB/s, and only objects of 72 MB and more arrive at 72 MB/s or better.
`shard_rule` evaluates $s_{90}$ with the fitted values of three tiers. For
the drives it takes a single reader with one request outstanding, the
patient reader of the dashed curves in the plot of the drives.

```{.python .input #memory-tiers-shard-rule}
%%tab pytorch
rule = d2l.shard_rule(links, fio, obj)
```

The host link and the drive want reads of about a megabyte, and the object
store wants 73 MB. Compare the first two rows. Their bandwidths differ by a
factor of ten, their latencies by a factor of eight in the other direction,
and the products nearly agree. The object store has by far the lowest
bandwidth and still wants by far the largest reads, because its latency is
nearly twenty thousand times that of the host link. Slow storage wants
large files because it is far away. Its slowness, if anything, makes them
smaller. This is why datasets are stored in *shards*, files of many
megabytes that each hold many examples, and why
:numref:`subsec_lm_tok_reference` wrote our corpus as large files of token
ids and not as one file per document.

## Placement of State
:label:`subsec_lm_hw_placement`

So much for the tiers. What has to live on them? A training job and a
serving job keep a handful of kinds of bytes, and these differ in two
respects that matter here: how many bytes there are, and how often the GPU
needs each of them. :numref:`tab_lm_hw_placement` lists them for Qwen3-8B,
for which the number of parameters $N$ is 8.2 billion.

:The state of a training job and of a serving job, for Qwen3-8B ($N$ = 8.2 billion parameters, mixed precision): its size, and how often the GPU needs every byte of it.
:label:`tab_lm_hw_placement`

| state | bytes | for Qwen3-8B | the GPU needs every byte |
|---|---|---|---|
| weights, bf16 | $2N$ | 16.4 GB | at least once in every step |
| gradients, bf16 | $2N$ | 16.4 GB | within every training step |
| master weights and two moments, fp32 | $12N$ | 98 GB | once per training step |
| activations | grows with the tokens per step | | twice: written in the forward pass, read once in the backward pass |
| key–value cache | $k_\textrm{KV}$ per token of context | 144 KiB per token | at every decode step of its sequence, and not at all while the sequence waits |
| dataset, as token ids | 2 bytes per token | 2 TB per trillion tokens | once per pass over the data, in order |
| checkpoint | the fp32 state, at least | 98 GB | never: written now and then, read after a failure |

The second and third columns were the problem of the opening: the first
three rows add up to the 131 GB that no card holds. The last column decides
what can be done about it. Bytes that the GPU needs again every few
milliseconds, as a decoder needs all of its weights for every token, will
have to stay next to it. Bytes that it needs once per training step may be
farther away, if a step is long. Bytes that it needs once per hour may be
anywhere. Activations do not fit this order, since a longer step has more
of them, and we shall treat them separately. The default placement ignores
all of these differences and puts everything except the dataset and the
checkpoints into GPU memory.

In serving the same thought leads to tiers for the key–value cache. A
conversation that waits for its user needs none of its cache until the next
turn arrives. Meanwhile the cache occupies GPU memory that an active
sequence could use, and capacity was what bound the decode batch in
:numref:`sec_lm_workload_hardware`. Serving systems therefore move waiting
caches down, to host memory first and then to drives that several servers
share, and fetch them back when the conversation continues
:cite:`Qin.Li.He.ea.2024`. Datasets and checkpoints live on drives and in
object stores already. For a checkpoint the question is how long its write
stalls training. It is a question about the bandwidths of this section, and
:numref:`sec_lm_checkpoints` will answer it.

"Once per step" and "if a step is long" are not yet a rule. The next part of
the section makes them one.

<!-- Figure slot: fig_lm_hw_state_placement: each kind of state of the table (weights, gradients, optimizer state, activations, KV cache, dataset, checkpoints) drawn on the tier where it lives by default and on the lowest tier that the offload condition allows. -->

## The Offload Condition
:label:`subsec_lm_hw_offload`

Let a step of the GPU consist of $F$ FLOPs, and suppose that during the
step $S$ bytes have to cross a link of bandwidth $\beta_\textrm{link}$.
They may be state that lives on the far side and is needed here, or results
that are needed there. The GPU achieves $P_\textrm{eff}$ FLOP/s. If the
transfer runs while the GPU computes, the step takes the longer of the two
times, and the GPU never waits for the link provided that

$$
\frac{F}{P_\textrm{eff}} \;\geq\; \frac{S}{\beta_\textrm{link}},
\qquad\textrm{that is,}\qquad
\frac{F}{S} \;\geq\; R_\textrm{link} = \frac{P_\textrm{eff}}{\beta_\textrm{link}}.
$$
:eqlabel:`eq_lm_hw_offload_overlap`

We call this the *offload condition*. Its right-hand side is the ridge
point of :numref:`sec_perf_model` with the link in the place of the chip's
memory: the number of FLOPs that the GPU can perform while one byte crosses
the link. Its left-hand side is a property of the workload, the FLOPs that
it performs for each byte it moves. State may live across a link when the
work done per byte that crosses exceeds the ridge of the link. An exercise
of :numref:`sec_hardware` asked for the ridge of a link. Here the ridge
decides something.

For the box the ridge is quickly computed. In
:numref:`subsec_lm_hw_calibrate` the best bf16 matrix product of the card
ran at $P_\textrm{eff} = 172$ TFLOP/s, and the pinned link delivers 25
GB/s, so $R_\textrm{link}$ is about 7,000 FLOPs per byte. Against its own
memory, which we measured at 0.95 TB/s, the same card has a ridge of about
180 (the 164 of :numref:`sec_lm_workload_hardware` came from its
datasheet). Host memory is forty times farther away than GPU memory, in the
one sense of distance that matters to a computation.

The word "provided" hides three assumptions. The transfer overlaps the
computation completely, which takes an implementation that never makes the
GPU wait for a byte before it is due. The link carries nothing else. And
whoever sits at the far end keeps up. The last of the three is the one that
will fail us.

### Optimizer State in Host Memory
:label:`subsec_lm_hw_offload_optimizer`

The smallest case worth computing is also the most useful one. Keep the
bf16 weights and gradients on the GPU, and move the fp32 master weights and
both moments, 12 of the 16 bytes per parameter, to pinned host memory,
where the CPU runs the optimizer. This is ZeRO-Offload
:cite:`Ren.Rajbhandari.Aminabadi.ea.2021`. In every step the gradients
travel down, $2N$ bytes in bf16. The CPU updates the master weights, and
the new weights travel up in bf16, another $2N$ bytes. A PCIe link has
wires of its own for each direction. Let us assume, for now, that each
direction gets its full rate while the other is busy. Then each has $2N$
bytes to move in the time of one step. A step over $T$ tokens costs about
$6N$ FLOPs per token (:numref:`sec_lm_workload_hardware`), so $F = 6NT$.
The offload condition reads
$6NT / P_\textrm{eff} \geq 2N / \beta_\textrm{link}$, or

$$
T \;\geq\; T_\textrm{link} = \frac{P_\textrm{eff}}{3\,\beta_\textrm{link}}
= \frac{R_\textrm{link}}{3}.
$$
:eqlabel:`eq_lm_hw_offload_tlink`

The number of parameters has dropped out. A model of twice the size has
twice the bytes to move and twice the work per token behind which to hide
them. The condition therefore concerns the size of a step and not the size
of a model: an offloaded optimizer costs no time as long as each GPU
processes enough tokens per step, and the threshold is the same for one
billion parameters and for a hundred billion. Of the results of this
section, this is the one to remember. As a round case, a GPU that sustains
250 TFLOP/s behind a link of 25 GB/s needs
$250 \cdot 10^{12} / (3 \cdot 25 \cdot 10^{9})$, about 3,300 tokens per
step. One sequence of 4,096 tokens is enough. `offload_breakeven` is the
formula as a function. The bytes per parameter and direction are an
argument, since other number formats move other amounts.

```{.python .input #memory-tiers-offload-breakeven}
%%tab pytorch
def offload_breakeven(p_eff, link_bw, bytes_per_param_per_dir=2):  #@save
    """T_link, the tokens per GPU and step above which the transfers of an
    offloaded optimizer (bytes_per_param_per_dir down and as many up per
    parameter, full duplex) hide behind the step's 6 N T FLOPs:
    6 N T / p_eff >= b N / link_bw, so T >= p_eff b / (6 link_bw)."""
    return p_eff * bytes_per_param_per_dir / (6 * link_bw)
```

Is the link the only thing that has to keep up? It is not, and it turns out
not even to be the slowest. At the far end a CPU has to run AdamW over $N$
parameters in every step. Let $s_\textrm{adam}$ be the time that it needs
per parameter. Its update hides behind the step if $6NT / P_\textrm{eff}
\geq N s_\textrm{adam}$, which gives a second threshold of the same kind,

$$
T \;\geq\; T_\textrm{cpu} = \frac{P_\textrm{eff}\, s_\textrm{adam}}{6},
$$

again without $N$. What sets $s_\textrm{adam}$? The arithmetic of AdamW
costs a modern processor almost nothing. What takes time is the memory
traffic. For each parameter the update moves three groups of operands:

- it reads the bf16 gradient and writes it as fp32, 2 + 4 bytes;
- it reads the master weight, the gradient and both moments and writes the
  weight and the moments, 16 + 12 bytes;
- it reads the new weight and writes it as bf16, 4 + 2 bytes.

That makes $q = 40$ bytes of operands. If all of them traveled between the
cores and memory at the 90 GB/s of the triad, a parameter would take 0.45
ns. The triad's 90 GB/s is the rate that goes with this count, since both
leave out the write-allocate reads.

The next cell measures $s_\textrm{adam}$ on eight threads. It prints both
thresholds for the fastest that the GPU could go, the $P_\textrm{eff}$ of
its best matrix product, which `hw_calibrate` reads from the recorded
microbenchmarks. (In the output, `beta_l` is our $\beta_\textrm{link}$ and
`B_triad` the rate of the triad.)

```{.python .input #memory-tiers-offload-threshold}
%%tab pytorch
calib = d2l.hw_calibrate(log=d2l.hw_box_log('box-microbench'))
P_eff = calib['P_eff_bf16']  # FLOP/s, the GPU's best bf16 product
s_adam = d2l.hw_cpu_adam_bench(threads=8)  # seconds per parameter
q = 2 + 4 + 16 + 12 + 4 + 2  # bytes of operands per parameter
B_triad = dram['triad']  # GB/s, so q / B_triad is in ns
T_link = d2l.offload_breakeven(P_eff, beta_pinned)
T_cpu = P_eff * s_adam / 6
print(f'CPU update: {s_adam * 1e9:.2f} ns per parameter; q / B_triad = '
      f'{q} B / {B_triad:.0f} GB/s = {q / B_triad:.2f} ns')
print(f'at P_eff = {P_eff / 1e12:.0f} TFLOP/s: T_link = P_eff / (3 beta_l) '
      f'= {round(T_link, -2):,.0f} tokens per GPU')
print(f'T_cpu = P_eff s_adam / 6 = {round(T_cpu, -2):,.0f} tokens per GPU: '
      f'the {"CPU" if T_cpu > T_link else "link"} binds')
```

The update takes 0.34 ns per parameter. This is less than the 0.45 ns of
our count, which was therefore no lower bound. Part of the traffic never
leaves the caches: the fp32 gradient of a tensor, for one, is written and
read again at once. The count is right to within a third, and we ask no
more of it.

The thresholds are 2,300 tokens for the link and 9,700 for the CPU. The
link, on which the derivation spent all its care, is not the limit. By
these numbers the processor that runs Adam is four times slower than the
wire that feeds it. More memory channels would lower the threshold of the
box, and a faster link would not (exercise
:exref:`ex_lm_hw_tiers-eight-gpus` asks what happens when eight GPUs share
one host). Note also that $N$ has dropped out of the thresholds and not out
of the step: 8.2 billion parameters at 0.34 ns each are almost 3 s of
update, so an offloaded Qwen3-8B wants steps that last at least as long.

We should also say what offloading does not do for the box. It removes 12
of the 16 bytes per parameter. The remaining four, weights and gradients in
bf16, come to 33 GB for Qwen3-8B, and a card of the box has 24. Offloading
alone does not bring this model onto one of our cards, and the run that
tests the condition uses a smaller one.

### The Offloaded Run
:label:`subsec_lm_hw_offload_run`

Now the experiment. The model is a transformer in the style of Qwen3 with
0.82 billion parameters: 16 layers of width 2,048 and a vocabulary of
32,768 tokens, with one embedding matrix for input and output. Its bf16
weights and gradients are on one GPU. Its master weights and moments, 12
bytes per parameter or about 10 GB, are in pinned host memory. A step of
$T$ tokens runs as micro-batches of 4,096 tokens with gradient
accumulation, so the memory for activations does not grow with $T$. (Below
4,096 tokens a step is one shorter sequence.)

One detail of ZeRO-Offload makes the overlap possible, and it has a cost.
If a step waited for its own update, the gradients that appear last, those
of the first layer, would have to go down, be processed and come back
before the next forward pass could start, and the GPU would stand idle
meanwhile. The *delayed parameter update* removes the wait. While the
gradients of step $k$ are sent down and processed, the GPU already computes
step $k+1$ with the weights that it has. The update of step $k$ has the
whole of step $k+1$ in which to arrive, and it is installed before step
$k+2$. The weights that a step uses are thus one update stale. In our run
each gradient tensor leaves on a side stream as soon as the backward pass
has finished it, a thread on the CPU updates each tensor as it lands, and
the new weights return on a second side stream.

With a whole step as the window, the predicted time of a step is the largest
of three times: for computing, for transferring and for updating. The run
measures each of the three on its own, and the offloaded step at eight sizes
from 1,024 to 131,072 tokens. One correction is needed before we compare.
This model does not train at $P_\textrm{eff}$, and no training step does,
since a step is more than one ideal matrix product. The thresholds of the
previous cell are therefore upper bounds for this run, and `plot_offload`
computes the run's own threshold from its own times: the step size at which
computing takes as long as the slower of transferring and updating.

```{.python .input #memory-tiers-offload-run}
%%tab pytorch
run = d2l.hw_offload_run('box')
d2l.plot_offload(run)  # predicted from the run's own rate and times
```

The run trains at 88 TFLOP/s, about half of $P_\textrm{eff}$. Its transfers
alone take 0.09 s per step, and its update takes 0.38 s while the GPU is
busy beside it (0.31 s when it runs alone). The CPU binds here as well, and
the threshold of the run is the size of a step that takes 0.38 s to
compute, 6,700 tokens.

The plot shows the two regimes. Up to 4,096 tokens the offloaded step, in
orange, takes the same time whatever its size, the time of the CPU's
update: the GPU has finished and waits. From 8,192 tokens on it follows
the blue line of a step that only computes. The corner between the two, as
fitted to the measured points, lies at 6,600 tokens, against the 6,700
predicted. The two agree to within a tenth, which is as much as one may ask
of a formula that takes the largest of three times. Above twice that size
the offloaded step is 0.02 s longer than the step that only computes and
runs no optimizer at all, less than 3% of a step of that length. An
optimizer that lives forty times farther from the GPU than its own memory
costs two hundredths of a second per step, once the steps are long enough.

The red curve is the same run with 32 threads for the optimizer in place of
8, and it is slower everywhere. The last line says why. At 8,192 tokens the
GPU's own work takes 0.45 s when it runs alone and 0.46 s beside eight
optimizer threads, but 0.65 s beside 32. Memory limits the update, so the
additional threads hardly speed it up, and they compete with the one thread
that matters most, the thread that launches the kernels of the GPU. A CPU
optimizer should use few threads, bound to cores, and leave the launching
thread a core of its own.

Two limits of the experiment should be stated. It measures time and
nothing else. That training with weights one update stale reaches the same
loss is a finding of the authors of ZeRO-Offload, who switch the delay on
after the early steps of training, and we have not repeated it.

And the link term of our formula was too generous. It granted each
direction the 25 GB/s of the plateau, at which the $2N$ bytes of this model
would cross in under 0.07 s. Sent in both directions at once, the gradients
and the weights needed 0.09 s. That is about 36 GB/s for the two directions
together, or 18 each way. It is also the rate that two cards behind one
host bridge received together, which suggests that the two directions of
one card share a bridge much as two cards do. At 18 GB/s each way and the
full $P_\textrm{eff}$ the threshold of the link is a little over 3,000
tokens and not 2,300. The wire is three times faster than the processor,
then, and not four. The slower CPU hid the difference here. Behind a faster
processor it would show.

### Weights, Active Caches and Activations
:label:`subsec_lm_hw_offload_weights`

The same condition says which bytes have to stay. Take the weights of a
decoder. A decode step for a batch of $b$ sequences performs about $2N$
FLOPs per sequence and reads all $2N$ bytes of the bf16 weights. If the
weights lived in host memory, every step would pull $2N$ bytes across the
link for $2Nb$ FLOPs of work, that is, $b$ FLOPs per byte. The offload
condition then demands $b \geq R_\textrm{link}$, a batch of about 7,000
sequences on the box. No interactive service has such a batch on one GPU;
capacity stopped ours at 17 sequences of 2,048 tokens
(:numref:`sec_lm_workload_hardware`). Weights can be streamed from host
memory or from a drive only when nobody is waiting for the tokens. FlexGen
:cite:`Sheng.Zheng.Yuan.ea.2023` does this for offline jobs, and
ZeRO-Infinity :cite:`Rajbhandari.Ruwase.Rasley.ea.2021` extends the
offloading of training state to drives under the same accounting. The
key–value cache of an active sequence is in the position of the weights: a
decode step reads all of it and performs far too little arithmetic per byte
(exercise :exref:`ex_lm_hw_tiers-active-kv`).

Activations lie between the optimizer's state and the weights. A layer
writes them in the forward pass and reads them once, in the backward pass
of the same step, so every byte that is kept in host memory crosses the
link twice. A block keeps about $20d$ values per token for the backward
pass, where $d$ is the width of the model (:numref:`subsec_mp-anatomy`),
and in bf16 each value has two bytes. The bytes and the FLOPs of a step
thus grow together with its tokens, and no step is long enough to help.
What decides is the model: the FLOPs per byte grow with its width. For
Qwen3-8B they come to about 7,000, which happens to be the ridge of the
box's link (exercise :exref:`ex_lm_hw_tiers-activations`). On paper this
case is too close to call, and the paper was generous, since it gave the
link its full rate in both directions. Activations may leave a GPU that has
wide layers and a fast link. On the box they are better left where they
are.

### Cached Prefixes
:label:`subsec_lm_hw_kv_reuse`

A cache that is not in use is another matter. Suppose that a prefix of $n$
tokens has been computed before: a system prompt that every request shares,
a long document, the earlier turns of a conversation. Its cache occupies
$n\,k_\textrm{KV}$ bytes, at 144 KiB per token for Qwen3-8B. When a request
arrives that begins with this prefix, the server can load the cache from
the tier on which it was parked, or it can run the prefill again.

Which is faster? Loading takes $\alpha + n\,k_\textrm{KV} / \beta$, with
the latency and the bandwidth of the tier. Recomputing takes a prefill,
whose FLOPs :numref:`subsec_lm_hw_cards` counted in two terms. The matrices
of the layers contribute $2 N_\textrm{body}\, n$. Here $N_\textrm{body}$
counts the parameters of the layers alone, 6.95 billion of the 8.2 for
Qwen3-8B, because the embedding is a lookup and the output head runs for
the last token only. Attention adds a term that grows with $n^2$ and equals
the first at the crossover length $n_\times$, about 47,000 tokens for this
model. If we set the latency aside, loading is the faster of the two when

$$
\frac{n\,k_\textrm{KV}}{\beta} \;<\;
\frac{2 N_\textrm{body}\, n\,(1 + n / n_\times)}{P_\textrm{eff}}.
$$

The length $n$ cancels except in the correction for attention, and what
remains is a condition on the bandwidth of the tier:

$$
\beta \;>\; \frac{k_\textrm{KV}\, P_\textrm{eff}}
{2 N_\textrm{body}\,(1 + n / n_\times)}.
$$
:eqlabel:`eq_lm_hw_kv_breakeven`

To first order the length of the prefix does not matter: a tier is fast
enough to hold caches or it is not. For Qwen3-8B and the $P_\textrm{eff}$
of the box, the threshold is 1.8 GB/s for short prefixes and falls to about
1 GB/s at the full context of 40,960 tokens. It is the offload condition
once more. A prefill performs $2 N_\textrm{body} / k_\textrm{KV}$, about
94,000, FLOPs for every byte of cache that it leaves behind, and a tier may
hold caches if its ridge $P_\textrm{eff} / \beta$ lies below that number.
`kv_load_vs_recompute` evaluates both times, with the latency and with the
full prefill model, and searches for the shortest prefix from which loading
is at least as fast.

```{.python .input #memory-tiers-kv-def}
%%tab pytorch
def kv_load_vs_recompute(cfg, n, link_bw, p_eff, chip=None,  #@save
                         alpha=0.0, n_max=None, beta_eff=None):
    """Seconds to load the KV cache of prefixes of n tokens over a link
    (alpha + n k_KV / link_bw) and to recompute them (ServingModel's
    prefill_time at p_eff and the memory rate beta_eff, by default the
    chip's datasheet; chip None: FLOPs alone), and the crossover: the
    shortest prefix up to n_max (the model's context) from which loading
    is at least as fast (inf if none)."""
    chip = d2l._flops_only_chip(p_eff) if chip is None else chip
    m = d2l.ServingModel(cfg, chip, calib=dict(
        P_eff_bf16=p_eff, beta_eff=beta_eff or chip.mem_bw_tbs * 1e12))
    k = m.kv_bytes_per_token()  # bytes of K and V per token, all layers
    n_max = n_max or cfg.max_position_embeddings

    def times(x):
        return alpha + x * k / link_bw, np.array([m.prefill_time(int(v))
                                                  for v in x])
    grid = np.unique(np.geomspace(1, n_max, 400).astype(int))
    load, recompute = times(grid)
    loses = np.flatnonzero(load > recompute)  # the last prefix it loses at
    first = 0 if len(loses) == 0 else loses[-1] + 1
    load_n, recompute_n = times(np.asarray(n))
    return dict(n=np.asarray(n), load_s=load_n, recompute_s=recompute_n,
                k_kv=k, n_max=n_max,
                crossover=grid[first] if first < len(grid) else np.inf)
```

We apply it to a prefix of 8,192 tokens, whose cache is 1.2 GB, and to the
three tiers of the shard table with their fitted $\alpha$ and $\beta$.

```{.python .input #memory-tiers-kv-recompute}
%%tab pytorch
prefix = 8192  # tokens of a cached prompt
kv = {tier: d2l.kv_load_vs_recompute(cfg_8b, [prefix], r.beta, P_eff, chip,
                                     alpha=r.alpha,
                                     beta_eff=calib['beta_eff'])
      for tier, r in rule.iterrows()}  # fitted alpha, beta; NVMe: one reader
d2l.show_table(pd.DataFrame({
    'load 8K (ms)': [x['load_s'][0] * 1e3 for x in kv.values()],
    'recompute 8K (ms)': [x['recompute_s'][0] * 1e3 for x in kv.values()],
    'load wins from': [d2l.prefix_words(x['crossover'], x['n_max'])
                       for x in kv.values()]}, index=kv))
```

Recomputing the prefix takes about 0.8 s. Loading its cache from host
memory takes 49 ms, sixteen times less, and loading wins for a prefix of
any length, because recomputing even a short prefix has to read every
weight once. From the drive, read by a single reader with one request
outstanding, loading takes about half a second. It still wins at every
length, by a factor of 1.6, and a reader that kept many requests
outstanding would do about three times better. From the object store
loading takes 15 s and never wins within the context of the model. The
bandwidths of the three tiers, 25, 2.5 and 0.08 GB/s, lie far above the
threshold, just above it and far below it, as the three outcomes require.

The tiers of a key–value cache are therefore GPU memory, host memory and
fast drives, in this order, and there they end. The table leaves two things
out. A cache that is loaded from a drive still has to cross the host link,
and a tier that many servers share divides its bandwidth among them. Both
move the numbers, and neither changes the order.

## Data Loading
:label:`subsec_lm_hw_dataloading`

We have not yet asked the oldest question about storage in machine
learning: can the drives feed the GPUs? For images the answer is often no,
unless one takes care. For a language model one multiplication settles it.
Our corpus is stored as token ids of two bytes each
(:numref:`subsec_lm_tok_reference`). A server that trains at a million
tokens per second, a generous rate for one machine, reads two megabytes per
second. The cell measures what the drives deliver for such a file, read
once with `O_DIRECT`, and how fast `PackedStream`, the loader of
:numref:`sec_lm_data_path`, turns it into batches on a single core.

```{.python .input #memory-tiers-data-rate}
%%tab pytorch
shards = d2l.fwedu_shards('100m')
read = d2l.hw_shard_read(shards, tokens=2**26)
tokens_per_s = 1e6  # a node training at a million tokens per second
need = tokens_per_s * shards.dtype.itemsize  # bytes/s of text
print(f'needed at 1M tokens/s: {need / 1e6:.0f} MB/s, '
      f'{round(read["drive_bps"] / need, -2):,.0f}x below the drive')
assert read['drive_bps'] > 1000 * need  # three orders of magnitude
```

The drives deliver 2.7 GB/s to a single reader of this file, and one core
of the loader produces more than fifty million tokens per second. The
demand is 2 MB/s, lower by three orders of magnitude, and the assertion at
the end of the cell holds it to that. Text pretraining is never bound by
storage. A corpus of a trillion tokens is 2 TB, the size of the drive in
the box.

What is bound by storage lies around the training loop. The preparation of
a corpus reads and writes the raw text many times over
(:numref:`chap_lm_data`). Images, audio and video bring megabytes per
example where text brings bytes per token. And a checkpoint writes the
whole state at once.

For the token stream itself, bandwidth is the wrong thing to optimize.
Three other things matter. The shards have to be large enough for the tier
on which they live, by the rule above. The position in the stream has to be
a small piece of state that a restarted run can restore, as the cursor of
`PackedStream` is. And opening a shard should cost one latency and not one
latency per example. The libraries that stream datasets from object stores
are built around this list: shards of a fixed size, an index, and a
position from which a run can resume in the middle of an epoch.

## The Same Measurements on a Data-Center Server
:label:`subsec_lm_hw_tiers_node`

Everything above was measured on one machine with consumer cards, one CPU
socket and two drives. A second run is planned on a data-center server:
eight A100 cards of 40 GB, two CPU sockets, a shared file system and
GPUDirect Storage, a path on which a drive delivers its bytes into GPU
memory without a stop in host memory. That run does not exist yet. The cell
is ready for its log, and today it prints one line, which says that the run
has not been made.
<!-- campaign: lm-hw-node-storage-v1 -->
<!-- When the log is registered: its entry `node` holds the per-NUMA host-copy sums, GPUDirect Storage against the bounce buffer, the shared file system and the skips; the cell then also calls `d2l.show_node_storage(log)`, and the predictions below are replaced by its lines. -->

```{.python .input #memory-tiers-node-twin}
%%tab pytorch
node = d2l.tier_table(d2l.hw_campaign_log('node-storage'))
```

Here is what the log should show, and what would contradict us.

The host links come first. Each A100 of such a server, whether it is a card
in a slot or a module on a board, reaches the host over the same kind of
link, PCIe of the fourth generation with 16 lanes. Its pinned copies should
therefore settle between 24 and 27 GB/s, the range of our measurements and
of the packet estimate. A rate of 27 to 28 would mean larger payloads than
we assumed, a rate above 28 an error of measurement, and a rate below 20 an
idle link or a buffer in the wrong place. Where two cards sit behind one
PCIe switch, we expect the pair to share a limit as the pairs of the box
do.

A buffer can be in the wrong place on that server in a way that the box
does not know. With two sockets, a buffer in the memory of one socket that
is copied to a GPU of the other has to cross the connection between the
sockets. We expect such copies to be slower and cannot say by how much.
Equal rates from both sockets would mean that the connection has bandwidth
to spare.

Then GPUDirect Storage. One drive delivers a few GB/s, and the host link
delivers 25. With or without the stop in host memory, the drive should bind,
and from a single drive the two paths should deliver about the same number
of bytes per second. What the direct path saves is the CPU's copy and the
traffic in host memory. A direct path several times faster than the staged
one from a single drive would contradict this reasoning. One trap is known
in advance. If the kernel module of GPUDirect Storage is not loaded,
NVIDIA's benchmark `gdsio` runs in a *compatibility mode*, which stages
through host memory under the name of the direct path. The log has to say
which mode ran.

Last, the shared file system. Its latency per file should lie between the
tens of microseconds of a local drive and the tenth of a second of the
object store, and :eqref:`eq_lm_hw_shard_eff` then gives its shard size. We
expect many small files to read far more slowly than the same bytes in a few
large ones. If they do not, the rule about shards is weaker than we have
made it sound.

State that moves down a tier is still the state of one GPU, and the link
that carries it ends at one card. The 33 GB of Qwen3-8B that have to stay
in GPU memory did not fit a card of the box even after the optimizer had
left. Such a model has to be divided among several GPUs. Then bytes travel
from card to card in every step, through the very host bridges that
limited our copies to four cards and our traffic in two directions. How
they get from one GPU to another, and how fast, is the subject of
:numref:`sec_lm_server_paths`.

## Summary

State may live on a slower and larger tier when the GPU performs more FLOPs
for each byte that crosses the link than the ridge of the link,
$P_\textrm{eff} / \beta_\textrm{link}$, about 7,000 for the host link of
the box. For an optimizer in host memory this becomes a minimum number of
tokens per GPU and step that does not depend on the size of the model. On
the box the CPU's pass of AdamW sets that number and the link does not, and
a training run went from waiting to full overlap at the predicted step
size. The same condition keeps weights and active caches in GPU memory, and
it lets a waiting cache be parked on any tier that delivers more than one
to two GB/s: host memory or a fast drive. The rates have to be measured,
because a datasheet gives ceilings: a pinned copy gets four fifths of the
line rate of PCIe, and the missing fifth belongs to the protocol. A read
gets nine tenths of the bandwidth of a tier only above $9\alpha\beta$
bytes, which is why datasets are kept in large shards, and at two bytes per
token text pretraining is never bound by storage.

## Exercises

1. **An active cache across the link.** Suppose that the key–value cache of
   every active sequence lived in pinned host memory and that each decode
   step fetched it over the host link. A step for $b$ sequences with a
   context of $L$ tokens then moves $b L k_\textrm{KV}$ bytes.
    1. A decode step performs about $2 N_\textrm{act}$ FLOPs per sequence.
       Here $N_\textrm{act}$ = 7.6 billion counts the parameters of
       Qwen3-8B with which a token is multiplied, that is, the layers and
       the output head. Show that the offload condition
       :eqref:`eq_lm_hw_offload_overlap` bounds the context $L$ and that
       the batch cancels. Evaluate the bound for $k_\textrm{KV}$ = 144 KiB
       and the ridge of the box's host link.
    1. Decode is bound by memory bandwidth and not by FLOPs: the step takes
       $(W + b L k_\textrm{KV}) / \beta_\textrm{eff}$, with $W$ = 15.1 GB
       of weights and $\beta_\textrm{eff}$ = 920 GB/s
       (:numref:`sec_lm_workload_hardware`). Require that the link, at 25
       GB/s, needs no longer than the step. Show that this bounds the total
       cache $b L$, and compute the bound in tokens.
    1. What do the two bounds say about which caches a server may keep in
       host memory?
   :exlabel:`ex_lm_hw_tiers-active-kv`

1. **Activations across the link.** A transformer block keeps about $20d$
   values per token for the backward pass, where $d$ is the width of the
   model. Suppose that they are stored in bf16, sent to pinned host memory
   during the forward pass and fetched again during the backward pass.
    1. Qwen3-8B has $d$ = 4,096 and 36 layers, which hold $N_\textrm{body}$
       = 6.95 billion parameters. Compute the bytes of activations per
       token and layer, the FLOPs of a training step per token and layer,
       and the FLOPs per byte that crosses the link in one direction.
       Compare the result with the ridge of the box's host link.
    1. Show that the FLOPs per byte depend neither on the number of tokens
       in a step nor on the number of layers, and that they grow in
       proportion to $d$. Which models can offload their activations over
       a given link?
    1. The forward pass performs a third of the FLOPs of a step and has to
       send every byte. The backward pass performs two thirds and has to
       fetch every byte. By what factor does each pass miss the condition
       on the box? The activations of which layers could still be on their
       way down after the backward pass has begun, and what does it cost
       to let them?
   :exlabel:`ex_lm_hw_tiers-activations`

1. **Eight GPUs and one host.** Eight GPUs of one server offload their
   optimizers to the same host memory, and each processes $T$ tokens per
   step.
    1. The update of one GPU's state moves $qN$ bytes of host memory per
       step. Show that, averaged over a step, one GPU asks the host for
       $q P_\textrm{eff} / (6T)$ bytes per second, whatever the size of the
       model.
    1. Take $q$ = 40 bytes, GPUs that sustain 250 TFLOP/s and host memory
       whose triad runs at 90 GB/s, the rate that goes with this way of
       counting bytes. How many tokens per step must each GPU process so
       that the eight updates fit into the host's bandwidth? Compare with
       the threshold of the link.
    1. On the box, two cards behind one host bridge receive about 36 GB/s
       together, and the two directions of one card shared about as much.
       Suppose that a bridge passes 36 GB/s in all, for both of its cards
       and both directions. Recompute $T_\textrm{link}$ with the
       $P_\textrm{eff}$ of the box for the case that all four cards
       offload at once.
    1. Some servers join their processors to their GPUs by a link that is
       about twenty times faster than PCIe. What becomes of
       $T_\textrm{link}$ and of $T_\textrm{cpu}$ on such a machine, and
       which of the three assumptions behind the offload condition decides
       there?
    1. Name two changes to the server and one change to the optimizer that
       would lower the threshold of part 2.
   :exlabel:`ex_lm_hw_tiers-eight-gpus`

1. **PCIe packets.** The text estimated the rate of a host link from 20
   bytes of overhead per packet on the way from host to device, 24 on the
   way back, and a tenth of the link for acknowledgments and flow control.
    1. For payloads of 128, 256 and 512 bytes, compute the rate that this
       estimate allows in each direction on a link of 31.5 GB/s. Which
       payload agrees best with the 26 GB/s that we measured in huge pages
       in both directions?
    1. The two directions differ by four bytes per packet. By how much
       should their rates differ at the payload of part 1? Could
       measurements that move by a fifth from one buffer to the next show
       such a difference, and which buffers would you use to look for it?
    1. On a machine where you have administrator rights, `lspci -vv`
       prints the payload size in force as `MaxPayload` in the `DevCtl`
       line of a device. (The `DevCap` line states what the device could
       accept.) Read it for your GPU and repeat part 1 with your own
       plateau.
   :exlabel:`ex_lm_hw_tiers-packets`

1. **The page cache, measured.** Write a file of 2 GiB of random bytes to a
   local drive. Read it three times and time each read: twice with
   `dd if=FILE of=/dev/null bs=1M`, then once with `iflag=direct` added.
    1. Explain the three rates. Which of them is the drive? Why is the
       first read not a clean measurement either, on a machine that has
       just written the file?
    1. Which of the plots of this section would have shown host memory in
       place of the drives if `fio` had run without `O_DIRECT`, and at
       about what rate?
    1. The page cache is not only a trap. Under which conditions does it
       make the second epoch of a training run faster than the first, and
       how large may the dataset be for that on the box?
   :exlabel:`ex_lm_hw_tiers-page-cache`

1. **Queue depth.** With `fio`, read 4 KiB blocks at random offsets of a
   file of a few GiB with `O_DIRECT` (`--rw=randread --bs=4k --direct=1`),
   at queue depths of 1, 8 and 32 (`--iodepth`, with an asynchronous engine
   such as `io_uring`), for ten seconds each.
    1. Before you run depths 8 and 32, predict their reads per second from
       the result at depth 1, on the assumption that the drive serves
       outstanding requests in parallel.
    1. Where does the prediction fail on your drive? Relate the failure to
       the limit of 333,000 reads per second that we found on the box at a
       total depth of 256.
    1. A loader draws documents of a few kilobytes at random from a corpus
       on such a drive. What do your numbers say about the number of
       reading threads it should use?
   :exlabel:`ex_lm_hw_tiers-queue-depth`

1. **The shard rule, checked.** The frame `obj` of the object-store cell
   holds the size and the time of every range request, and `rule` holds the
   fitted $\alpha$ and $\beta$.
    1. For each size of the single stream, divide the measured rate by the
       fitted $\beta$ and compare the result with the $\eta(s)$ of
       equation :eqref:`eq_lm_hw_shard_eff`. Where is the model worst?
    1. With $\alpha$ = 0.1 s and $\beta$ = 80 MB/s, which share of the
       bandwidth does a range of 16 MiB get? How large would a shard have
       to be for 99%?
    1. A loader reads one training window of 2,048 tokens, 4 KB, per
       request from the local drive, as the patient reader of the shard
       table. Compute $\eta$ and the tokens per second that it delivers.
       Is that a problem for a server that trains at a million tokens per
       second? What does your answer say about when the rule matters?
   :exlabel:`ex_lm_hw_tiers-shard-check`

1. **Without the delay.** Consider the offloaded run without the delayed
   parameter update: the update of a step has to be installed before the
   next step begins. Use the run's numbers: 0.09 s for the transfers, 0.31
   s for the update on its own, and 56 µs of computing per token.
    1. If nothing overlapped, a step would take the sum of the three times.
       From which step size on would the overhead be below 10%?
    1. The gradient of a tensor exists once the backward pass has reached
       it, so its trip down and its update can begin while the backward
       pass continues. With which part of the step can the update overlap
       at most? Which tensor's update is exposed whatever one does, and why
       is that tensor an unlucky one in a model with a tied embedding of 67
       million parameters? Estimate its exposed time from 0.34 ns per
       parameter and the rate of the link.
    1. Set the time that the delay saves against the staleness that it
       introduces. For which step sizes would you train without the delay?
   :exlabel:`ex_lm_hw_tiers-exposed-tail`

1. **A cache store with two tiers.** This problem is open. A server keeps
   waiting key–value caches in host memory and, when that is full, on a
   local drive. A cache of $n$ tokens that is needed again saves the time
   of recomputing it less the time of loading it.
    1. Express the saving per hit and per byte of cache for each tier with
       :eqref:`eq_lm_hw_kv_breakeven` and the numbers of the table. Why
       does the length of the prefix hardly matter, and what matters in its
       place?
    1. Host memory is full. Propose a rule that decides which caches stay
       there, which move to the drive and which are dropped, from the
       probability that a cache is needed again and from its size.
    1. The drive is shared by $r$ servers that read at the same time. How
       does the rule of part 2 change, and at which $r$ does the drive of
       the box stop being worth using for Qwen3-8B?
   :exlabel:`ex_lm_hw_tiers-kv-store`

<!-- slides -->

::: {.slide}
::: {.cover}
[Dive into Deep Learning · §22.4]{.kicker}

Memory and Storage Tiers<br>**tiers and their rates · the host link · drives and object stores · the offload condition · cached prefixes · shards**
:::
:::

::: {.slide title="State That Fits No Card"}
[The question]{.kicker}

Training Qwen3-8B in mixed precision holds 16 bytes per parameter: bf16
weights and gradients, fp32 master weights and two AdamW moments. On *the
box*, four RTX 4090 cards in one PCIe server:

@!memory-tiers-opening

- Host memory would hold the state twice, and drives and object stores hold
  far more. Each such *tier* is larger, cheaper, slower and farther away.
- Which bytes may live one tier down without stalling the GPU?

::: {.d2l-note}
The idea: a byte may live across a link if the GPU has enough arithmetic to
do while the byte is on its way.
:::
:::

::: {.slide title="A Ladder of Tiers" layout="tall-output"}
[Datasheets and publications]{.kicker}

One row per tier, each with a source and a date. Cost is a rank from 9 (most
expensive per byte) to 1. A dash means that no vendor states the number.

@!memory-tiers-tier-table

::: {.d2l-note}
Each step down costs a factor of 6 to 15 in bandwidth and far more in
latency: 90 ns for host memory, 50 µs for a drive, 60 ms for an object
store.
:::
:::

::: {.slide title="The Host Link: a Ceiling and a Model"}
[Between the GPU and host memory]{.kicker}

- **Ceiling.** PCIe of the fourth generation: 16 lanes at 16 Gb/s with 128
  data bits in every 130, so $16 \times 16 \times \tfrac{128}{130} / 8 = 31.5$
  GB/s per direction.
- **Pinned or pageable.** Copy engines read host memory directly only from
  pages that are locked in place. From pageable memory the driver first
  copies into a pinned buffer of its own.
- **A fixed cost.** A copy of $s$ bytes takes a latency plus the bytes over
  a bandwidth:

$$t(s) = \alpha + \frac{s}{\beta}$$

::: {.d2l-note .rule}
`fit_alpha_beta` fits $\alpha$ and $1/\beta$ by least squares with weights
$1/t^2$, so that the relative error of every point counts alike, from 4 KiB
to 1 GiB.
:::
:::

::: {.slide title="Timing a Copy on the GPU's Clock"}
[hw_h2d_bench]{.kicker}

Copies run back to back between two CUDA events, enough of them to last a
few milliseconds. A pinned copy is queued, a pageable copy blocks its caller.

@-memory-tiers-h2d-bench[12-21]

::: {.d2l-note}
The first round warms up. The function returns the median over the other
rounds and the rate that follows from it.
:::
:::

::: {.slide title="Four Precautions before Timing a Tier"}
[What a measurement of another machine needs]{.kicker}

| precaution | reason | otherwise |
|---|---|---|
| large copies | a small copy costs its latency and little else | a sweep that stops at a few MB reports too low a rate |
| a link under load | an idle PCIe link falls back to the first generation | the link looks eight times slower than it is |
| a buffer at rest in memory | bytes that the cores have just written are still in their caches, and the copy engine must be served from there | 18 GB/s in place of 26 for a buffer of 16 MiB |
| bound CPU threads | where threads land decides which caches and memory paths they share | two different rates on different launches |

::: {.d2l-note .warn}
A data loader that fills a pinned buffer and ships it at once works in the
slower case of the third row.
:::
:::

::: {.slide title="Pinned Copies Reach Four Fifths of the Line Rate"}
[Recorded sweep, 4 KiB to 1 GiB]{.kicker}

::: {.cols .vc}
::: {.col}
- **Pinned, host to device:** 25 GB/s (24 to 26 over the largest copies),
  79% of 31.5. Latency 5 µs.
- **Pinned, 2 MiB pages:** 26 GB/s in both directions at every size above
  a megabyte.
- **Pinned, 4 KiB pages, above 32 MiB:** levels from 23 to 26 GB/s, one per
  allocation. Device to host falls to 20.
- **Pageable:** 15 GB/s, three fifths of the pinned rate, and the caller is
  blocked.
:::

::: {.col .fig .big}
@!memory-tiers-host-link[out=2]
:::
:::
:::

::: {.slide title="The Missing Fifth: PCIe Packets"}
[An estimate, with the payload size assumed]{.kicker}

Data that a GPU reads from host memory arrive in packets with 20 bytes
besides the payload: a header of 12 bytes and 8 of framing and checksum.
Acknowledgments and flow control take about a tenth of the link.

| payload | share left for data | less a tenth, of 31.5 GB/s |
|---|---|---|
| 128 bytes | $128/148 = 86\%$ | 24.5 GB/s |
| 256 bytes | $256/276 = 93\%$ | 26 GB/s |
| measured, 2 MiB pages | 84% | 26 GB/s |
| measured, 4 KiB pages | 79% | 25 GB/s |

::: {.d2l-note}
The link delivers what its protocol allows. Buffers of small pages fall
below it above 32 MiB, by an amount that belongs to the allocation. A
conjecture for the cause: how the IOMMU maps a given allocation.
:::
:::

::: {.slide title="Four Cards Share Two Host Bridges" layout="tall-output"}
[Do four cards get four times one link?]{.kicker}

Copies of 256 MiB to one, two and four cards at once, as total rates, and
host memory measured with three operations on arrays of 2 GiB.

@!memory-tiers-four-cards

::: {.d2l-note}
No: 71 GB/s, 68% of four times one card. A pair behind one bridge gets 36
GB/s, a pair behind two bridges 50. Host memory reads 124 GB/s, so the
bridges bind and neither the links nor the memory do.
:::
:::

::: {.slide title="Host Memory Moves About 120 GB/s"}
[Eight channels of DDR4-3200: 204.8 GB/s on paper]{.kicker}

Before a core writes a cache line it reads the line from memory. This
*write-allocate* read moves bytes that the usual count leaves out.

| operation | counted bytes per element | counted rate | moved with write-allocate |
|---|---|---|---|
| sum of one array | 4 | 124 GB/s | 124 GB/s |
| copy | 8 | 82 GB/s | about 120 GB/s (12 bytes) |
| triad $a = b + 3c$ | 12 | 90 GB/s | 120 GB/s (16 bytes) |

::: {.d2l-note}
Three operations give one answer: three fifths of the channels' rate. A
compiled STREAM run on the box agrees. Why two fifths are missing was not
measured.
:::
:::

::: {.slide title="Drives: Fast for Large Reads at Depth"}
[fio with O_DIRECT, two mirrored NVMe drives]{.kicker}

::: {.cols .vc}
::: {.col .narrow}
- **At depth** (solid): 333,000 reads per second for small blocks, 7.3 GB/s
  for large ones. The limits meet at about 22 KB.
- **One request at a time** (dashed): an order of magnitude less for small
  blocks, under half even at 4 MiB.
- **Mirrors:** both drives serve reads, 88% of two datasheets.
:::

::: {.col}
@!memory-tiers-nvme[out=2]
:::
:::
:::

::: {.slide title="An Object Store: a Tenth of a Second, Then Megabytes"}
[Range requests over the public internet]{.kicker}

Ranges of 64 KiB to 64 MiB of one file in this book's bucket, one request
at a time and each on a new connection, then eight ranges at once.

@!memory-tiers-object-store

- **Latency** near 0.1 s: a name to resolve, a connection to open and
  encrypt, a request to answer.
- **One stream** delivers somewhat under 100 MB/s. The numbers move by tens
  of percent from hour to hour.

::: {.d2l-note .warn}
Eight streams hardly beat one here. One stream probably fills most of our
connection already (not tested).
:::
:::

::: {.slide title="The Box on the Ladders"}
[Datasheet bars, measured dots]{.kicker}

Bandwidth over more than five orders of magnitude, latency from nanoseconds
to a tenth of a second. A bar without a dot is a device that we do not own.

@!memory-tiers-tiers-measured[out=2]
:::

::: {.slide title="Datasheet and Measurement"}
[Where a datasheet states what was measured]{.kicker}

@!memory-tiers-tiers-measured[out=1]

- GPU memory and the mirrored drives come within a fifth of their
  datasheets.
- The host link reaches 0.79: the rest is packet overhead.
- Host memory reaches 0.60, and we cannot say why.

::: {.d2l-note .rule}
A datasheet bandwidth is a ceiling. The share that a machine delivers has to
be measured tier by tier.
:::
:::

::: {.slide title="The Shard Rule: Nine Times the Half-Bandwidth Size"}
[How large must a read be?]{.kicker}

A read of $s$ bytes takes $\alpha + s/\beta$ and gets this share of the
bandwidth:

$$\eta(s) = \frac{s}{\alpha\beta + s}$$

Half at $s = \alpha\beta$, nine tenths only at $s_{90} = 9\,\alpha\beta$.

@!memory-tiers-shard-rule

::: {.d2l-note}
The object store has the lowest bandwidth and wants the largest reads: its
latency is nearly twenty thousand times that of the host link. Slow storage
wants large files because it is far away.
:::
:::

::: {.slide title="Kinds of State and How Often the GPU Needs Them"}
[Qwen3-8B, 8.2 billion parameters]{.kicker}

| state | bytes | the GPU needs every byte |
|---|---|---|
| weights and gradients, bf16 | $4N$ = 33 GB | within every step |
| master weights and moments, fp32 | $12N$ = 98 GB | once per training step |
| activations | grow with the tokens per step | twice: written forward, read once backward |
| key–value cache | 144 KiB per token | every decode step, or not at all while its sequence waits |
| dataset, token ids | 2 bytes per token | once per pass, in order |
| checkpoint | the fp32 state | never, until a failure |

::: {.d2l-note}
How often a byte is needed, per unit of work, decides how far away it may
live.
:::
:::

::: {.slide title="The Offload Condition: a Link Has a Ridge"}
[The central derivation]{.kicker}

A step of $F$ FLOPs needs $S$ bytes to cross a link of bandwidth
$\beta_\textrm{link}$, while the GPU achieves $P_\textrm{eff}$. With the
transfer overlapped, the GPU never waits if

$$\frac{F}{S} \;\geq\; R_\textrm{link} = \frac{P_\textrm{eff}}{\beta_\textrm{link}}$$

- **Left:** the FLOPs that the workload performs per byte moved.
- **Right:** the FLOPs that the GPU can perform while one byte crosses.
- **The box:** 172 TFLOP/s over 25 GB/s is about 7,000 FLOPs per byte,
  against about 180 for the card's own memory as measured.

::: {.d2l-note .warn}
Assumed: complete overlap, a link with nothing else to carry, and a far end
that keeps up.
:::
:::

::: {.slide title="An Optimizer in Host Memory"}
[ZeRO-Offload]{.kicker}

Weights and gradients stay on the GPU in bf16. Master weights and moments,
12 of 16 bytes per parameter, move to pinned host memory, and the CPU runs
AdamW.

- **Per step:** $2N$ bytes of gradients go down while $2N$ bytes of new
  weights come up, for $F = 6NT$ FLOPs over $T$ tokens.
- **Condition:** $6NT / P_\textrm{eff} \geq 2N / \beta_\textrm{link}$, so

$$T \;\geq\; T_\textrm{link} = \frac{P_\textrm{eff}}{3\,\beta_\textrm{link}}$$

::: {.d2l-note .rule}
$N$ has dropped out. The condition concerns the size of a step, and it is
the same for one billion parameters and for a hundred billion. At 250
TFLOP/s and 25 GB/s: about 3,300 tokens.
:::
:::

::: {.slide title="The CPU Binds before the Link"}
[A second threshold]{.kicker}

The CPU needs $s_\textrm{adam}$ seconds per parameter, so
$T \geq T_\textrm{cpu} = P_\textrm{eff}\, s_\textrm{adam} / 6$. The update
moves 40 bytes of operands per parameter, 0.45 ns at the rate of the triad.

@!memory-tiers-offload-threshold

::: {.d2l-note}
The measured 0.34 ns lies below the count, since part of the traffic stays
in the caches. By these numbers the processor that runs Adam is four times
slower than the wire that feeds it. For 8.2 billion parameters an update
takes almost 3 s.
:::
:::

::: {.slide title="The Delayed Parameter Update"}
[What makes the whole step an overlap window]{.kicker}

- **Without a delay** the gradients that appear last would have to go down,
  be processed and return before the next forward pass, with the GPU idle.
- **With it** the GPU computes step $k+1$ on the weights that it has, while
  the update of step $k$ travels and is computed. It is installed before
  step $k+2$.
- **Cost:** every step uses weights that are one update stale.
- **Predicted step time:** the largest of the times for computing,
  transferring and updating.

::: {.d2l-note .warn}
Our run measures time only. That stale weights reach the same loss is a
finding of the authors of ZeRO-Offload, which we did not repeat.
:::
:::

::: {.slide title="From Waiting to Overlap at the Predicted Step Size"}
[0.82 billion parameters, optimizer in host memory]{.kicker}

::: {.cols .vc}
::: {.col}
- The run trains at 88 TFLOP/s. Its update takes 0.38 s, so the CPU binds.
  **Predicted** crossover 6,700 tokens, **measured** 6,600.
- Above twice that size the offloaded step is 0.02 s longer than computing
  alone.
- **Transfers** take 0.09 s with both directions busy: 18 GB/s each way,
  not 25. The wire is three times faster than the CPU, not four.
- **32 optimizer threads** (red) slow the GPU's own work from 0.45 to 0.65
  s: they compete with the thread that launches its kernels.
:::

::: {.col .fig .big}
@!memory-tiers-offload-run[out=2]
:::
:::
:::

::: {.slide title="Which State May Cross the Host Link"}
[One condition, five verdicts]{.kicker}

| state across the host link | FLOPs per byte moved | needed on the box | verdict |
|---|---|---|---|
| optimizer state, training | $3T$ | $T \geq 2{,}300$ tokens, 3,100 as measured (CPU: 9,700) | yes, for long steps |
| activations, width $d$ | grow with $d$, not with $T$ | at least 7,000; Qwen3-8B reaches about 7,000 | too close to call |
| weights of a decoder, batch $b$ | $b$ | $b \geq 7{,}000$ sequences | only for offline jobs |
| cache of an active sequence, context $L$ | about $10^5 / L$ | $L \leq 15$ tokens | no |
| token ids of the dataset | billions | always met | any tier |

::: {.d2l-note}
Even with the optimizer gone, weights and gradients are 33 GB for Qwen3-8B,
more than a card of 24 GB.
:::
:::

::: {.slide title="A Parked Cache: Load or Recompute"}
[A prefix of 8,192 tokens of Qwen3-8B, 1.2 GB of cache]{.kicker}

Loading takes $\alpha + n\,k_\textrm{KV}/\beta$. Recomputing is a prefill.
Without the latency, loading is faster when

$$\beta \;>\; \frac{k_\textrm{KV}\, P_\textrm{eff}}{2 N_\textrm{body}\,(1 + n / n_\times)}$$

which is 1.8 GB/s for short prefixes and about 1 GB/s at the full context.

@!memory-tiers-kv-recompute

::: {.d2l-note}
Cache tiers: GPU memory, host memory, fast drives. There they end.
:::
:::

::: {.slide title="Text Pretraining Is Never Bound by Storage"}
[Data loading]{.kicker}

A server that trains at a million tokens per second reads token ids of two
bytes each: 2 MB/s.

@!memory-tiers-data-rate

- **Storage binds elsewhere:** corpus preparation, images and video,
  checkpoints.
- **For the token stream:** shards above $9\alpha\beta$ of their tier, a
  cursor that a restart can restore, and one latency per shard, not per
  example.
:::

::: {.slide title="Pending: the Same on a Data-Center Server"}
[Predictions to check]{.kicker}

Not run yet: one server with eight A100 cards, two sockets, a shared file
system and GPUDirect Storage. The numbers of this deck are those of the box.

| quantity | prediction | what would contradict it |
|---|---|---|
| pinned plateau of one A100 | 24 to 27 GB/s | above 28: a measurement error; below 20: an idle link or a far buffer |
| a buffer on the other socket | slower, by an amount we cannot state | equal rates from both sockets |
| GPUDirect Storage, one drive | about the rate of the staged path | several times faster than staged |
| shared file system | per-file latency between a drive's and an object store's | small files as fast as large ones |
:::

::: {.slide title="Check: Ridges, Thresholds and Shards"}
[Check]{.kicker}

1. A GPU sustains 300 TFLOP/s behind a link of 50 GB/s. What is the ridge
   of the link, and from how many tokens per step does an offloaded
   optimizer hide behind compute?
2. A tier answers after 2 ms and then delivers 1 GB/s. Which read gets nine
   tenths of its bandwidth?
3. Why can the weights of a decoder that serves a batch of 16 not live in
   host memory?

::: {.fragment .fade-up}
::: {.d2l-note}
**Answers.** (1) 6,000 FLOPs per byte, and $T_\textrm{link}$ is a third of
it, 2,000 tokens, if the CPU keeps up. (2) $9\alpha\beta = 18$ MB. (3) The
step performs 16 FLOPs per byte of weights, and the link's ridge is
thousands.
:::
:::
:::

::: {.slide title="Summary: Which Bytes May Live One Tier Down"}
[Takeaways]{.kicker}

| question | answer | numbers on the box |
|---|---|---|
| When may state cross a link? | FLOPs per byte moved above $P_\textrm{eff}/\beta_\textrm{link}$ | 7,000 FLOPs per byte; about 180 for GPU memory |
| Optimizer in host memory? | yes, above a step size that ignores $N$ | link 2,300 to 3,100 tokens, CPU 9,700 |
| Weights, active caches? | no: $b$ FLOPs per byte of weights at batch $b$ | a batch of 7,000 would be needed |
| A waiting cache? | on tiers above 1 to 2 GB/s | 49 ms from host memory, 0.8 s recomputed |
| What does the host link deliver? | four fifths of the line rate, pinned | 25 GB/s; pageable 15; a bridge 36 |
| How large is a shard? | above $9\alpha\beta$ | 1 MB for a drive, 73 MB for an object store |
:::
