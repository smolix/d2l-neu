# Data Paths inside a Server
:label:`sec_lm_server_paths`

When we trained on four GPUs in :numref:`sec_multi_gpu_concise`, the cards
exchanged their gradients at about 2.4 GB/s. The same cards sit in PCIe
slots whose wires carry more than 30 GB/s in each direction, and
:numref:`subsec_lm_hw_host_link` has just measured a copy between pinned
host memory and one card at about 25 GB/s. One set of wires gives us three
rates, with a factor of ten between the last two. When we first met the gap,
we explained it in two steps. The cards of our machine cannot address each
other, so every byte makes a detour through host memory, and a copy between
two cards can then be no faster than a copy to one. The remaining factor of
ten we traced to the library that runs the exchange, which carries the
bytes along the detour with kernels of its own. Both statements were true.
They rested on one benchmark, on one pair of cards, in one machine, and we
shall see that even the choice of the pair was not innocent.

The next server you use will be wired differently. It may be a rented
machine with eight data-center GPUs, of which you know the hourly price and
little else. Which of its GPUs can exchange data quickly, and which only by
way of the CPU? How much faster is quickly? And does the difference matter
for the job you want to run? A training job does not copy bytes between two
cards for its own sake. It runs operations in which all cards send and
receive at once, and some of these load the wiring of a server far more
than others.

The idea of this section is to draw the server as a graph. Its nodes are
GPUs, switches, bridges and CPU sockets. Its edges are links, and every edge
has two numbers: a latency, the fixed time of any transfer, and a bandwidth.
With the graph in hand we can ask of any two cards which path their bytes
take, and of any operation how many bytes it pushes through the busiest
edge. We need not guess the graph. Every machine with NVIDIA GPUs prints it
on request, as a matrix.

In :numref:`sec_lm_memory_tiers` bytes left a GPU for host memory and for
storage, over the first link outside the chip. Here they travel from GPU to
GPU inside one server. The network between servers follows in
:numref:`sec_lm_networks`.

```{.python .input #server-paths-imports}
%%tab pytorch
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

The machine we ask first is *the box*, as this chapter calls the machine
this book is built on: four RTX 4090 cards in one PCIe server
(:numref:`fig_pcie_topology`). The command `nvidia-smi topo -m` prints, for
every pair of devices, a code for what lies between them, and
`nvidia-smi topo -p2p r` prints whether the driver lets one GPU read the
memory of another. `hw_capture` runs such a command and returns its text, so
on your machine this cell describes your machine, and the reading below
describes ours. `show_topo` prints the two matrices side by side. For
contrast it adds a line each for two machines that we did not measure. Their
matrices were posted by users in public GitHub issues, and the cell counts
the codes in them.

```{.python .input #server-paths-topology}
%%tab pytorch
topo = d2l.parse_topo_matrix(d2l.hw_capture('topo'))  # nvidia-smi topo -m
p2p = d2l.parse_topo_matrix(d2l.hw_capture('topo-p2p'))  # topo -p2p r
d2l.show_topo(topo, p2p, samples=('nvswitch-node', 'bridged-workstation'))
```

Read the left matrix first. `PHB` joins GPU 0 with GPU 1 and GPU 2 with
GPU 3: the path between such cards passes one *host bridge*, the point at
which PCIe devices attach to the CPU. `NODE` joins every other pair, whose
path passes two host bridges of the same CPU. So the four cards form two
pairs. The right matrix has the same entry for every pair, and it is not
good news: `CNS` stands for "chipset not supported", which is the driver's
way of saying that no card here may read another's memory. The line below
the matrices says that all four cards are attached to the same 64 CPU cores
and to one memory node.

The two sample machines look different. In the first, all 28 pairs of its
eight GPUs carry the code `NV12`: twelve NVLinks, direct links from GPU to
GPU of a kind that our cards do not have. In the second, a workstation with
five GPUs, two pairs carry that code, and the other eight pairs are related
only through PCIe switches (`PXB`) or across two memory nodes (`SYS`).

Three machines and five codes, then. The rest of this section turns the
codes into a graph and puts a rate on every edge. It measures the edges of
the one machine we own, and it counts what the operations of parallel
training ask of a graph. Two of the three machines have links that the box
lacks, and what we can say about those today is derivation and prediction.
We mark it as such.

## The Server as a Graph
:label:`subsec_lm_hw_server_graph`

A server contains more than GPUs, and bytes that leave a GPU pass through
some of the rest. Let us list the parts, from the GPU outwards.

Every GPU has a PCIe link to the host. The link ends in a host bridge, and
a tree of PCIe devices is rooted there. A CPU has several host bridges, and
each serves a few slots: on the box, GPUs 0 and 1 hang below one and GPUs 2
and 3 below another. Between a slot and its host bridge there may be a
*PCIe switch*, a chip that fans one link out into several. This is how
eight GPUs and their network cards (NICs) all find a place on two CPUs.

A server with two CPU sockets has two such forests, joined by the CPU
vendor's own interconnect between the sockets. The cores of a socket and
the memory attached to them form one or more *NUMA nodes*, for non-uniform
memory access: from a given core, memory on another node is farther away
than its own. The box has one socket, and its matrix reported one node.

Data-center GPUs have a second set of links that bypasses all of this.
*NVLink* runs from GPU to GPU. It comes in two forms, which correspond to
the two forms in which such a GPU is sold. A PCIe card plugs into a slot,
and two cards can be joined by an *NVLink bridge*, a connector across their
top edges. An SXM module has no slot. On the eight-GPU baseboard of a
training server it sits with seven others, and its NVLinks run through the
board to *NVSwitch* chips that connect every module to every other. In the
first form a GPU has one fast partner. In the second it has seven.

The topology matrix names what the path between two devices has to
traverse in this structure. :numref:`tab_lm_hw_topo_codes` lists the codes,
from near to far, in the words of the tool's own legend. A warning about
one word is in order. The word bridge does three jobs in this section, and
only one of the three is a connector that you can hold in your hand. A host
bridge is part of a CPU, an NVLink bridge joins two cards, and the plain
"PCIe bridges" of the legend are the ports of a PCIe switch.

:Relation codes of `nvidia-smi topo -m`: what the path between two devices of a server traverses, from near to far.
:label:`tab_lm_hw_topo_codes`

| code | the path between the two devices traverses |
|---|---|
| `NV#` | a bonded set of # NVLinks |
| `PIX` | at most a single PCIe bridge |
| `PXB` | several PCIe bridges, but no host bridge |
| `PHB` | a PCIe host bridge, typically in the CPU |
| `NODE` | the interconnect between two host bridges of one NUMA node |
| `SYS` | the interconnect between two NUMA nodes |

An edge of the graph needs a rate. For PCIe we can compute it. A link has up
to 16 *lanes*, and a lane is one differential pair of wires in each
direction. In the fourth generation of PCIe a lane carries 16 gigabits per
second, and of every 130 bits on the wire 128 are data. A link of 16 lanes
therefore moves

$$
16 \times 16\ \textrm{Gb/s} \times \frac{128}{130} \times \frac{1}{8}
= 31.5\ \textrm{GB/s}
$$

in each direction, and each generation doubles the rate of a lane. For
NVLink and its relatives there is nothing to compute from, so we transcribe
the vendors' pages, with the care that :numref:`subsec_lm_hw_ratios` asked
for: a vendor adds both directions. The 600 GB/s of an A100's NVLink are 300
GB/s each way, over twelve links. The "64 GB/s" that the same datasheet
prints for PCIe is both directions at the raw rate of the wires,
$2 \times 16 \times 16 / 8$, before the 128-of-130 coding. A transfer
travels in one direction and sees half of the headline. `links_table` loads
the sourced rows and computes the PCIe rows.

```{.python .input #server-paths-links-table}
%%tab pytorch
links = d2l.links_table()
```

The first column is the one to use. Within a single card the two kinds of
link lie an order of magnitude apart: an A100 reaches its host at 31.5 GB/s
and its NVLink partners at 300. The Gen 6 row is the raw rate of the wire,
before coding overhead. NVLink-C2C is a link of another kind. It joins a CPU
to its GPU in place of PCIe, at seven times the rate of a fifth-generation
PCIe link.

The last row shows why even the first column needs a second look. By AMD's
datasheet an MI300X has seven Infinity Fabric links of 64 GB/s per
direction, one to each of the seven other chips on its board. The 448 GB/s
of the table is their sum. A chip reaches it only while it talks to all
seven partners at once, and any one pair has 64. Behind an NVSwitch the
opposite holds: a GPU may spend all twelve of its links on one partner, and
has to divide them when it talks to several. The sum over a chip's links is
a property of the chip. How much of it a pair of chips sees is a property of
the graph.

Now the matrix can become a graph. Devices related by `PIX` or `PXB` hang
below a common PCIe switch, devices related by `PHB` below a common host
bridge, and devices related by `NODE` on a common NUMA node, while `SYS`
joins two NUMA nodes, which may be two sockets or two parts of one. A pair
marked `NV12` is joined by twelve NVLinks. When every pair of eight GPUs is
marked so, the twelve links cannot belong to one pair, since a GPU has
twelve in all and seven partners: the GPUs hang off a switch. `topo_graph`
applies these rules and labels each edge with its rate from the table, and
`show_edges` lists the edges.

```{.python .input #server-paths-graph}
%%tab pytorch
g = d2l.topo_graph(topo, links)
d2l.show_edges(g)
```

Four GPUs, two host bridges and one CPU: the box is a small tree, the one
that :numref:`fig_pcie_topology` draws. Two of its six edges have no rate.
They lie inside the processor, and no datasheet states how fast a CPU moves
bytes between two of its own host bridges. We shall have to measure them.

The two sample machines give other graphs. In the eight-GPU server every GPU
has one edge of 300 GB/s per direction to the switch, and the graph of its
GPUs is a star. The switch at the center is built so that traffic between
one pair does not slow another, which makes this the simplest machine to
reason about, and not the cheapest to build. The workstation has two edges
of that rate, one inside each bridged pair. Every other pair of its GPUs
communicates through PCIe switches, and its fifth GPU sits on the far NUMA
node, `SYS` away from the other four. A server that is sold with eight PCIe
cards in four bridged pairs carries the same idea through; the workstation
is a smaller and less regular instance of it.

<!-- Figure slot: fig_lm_hw_server_graph: an eight-GPU A100 server drawn
both ways, side by side: SXM modules as a star around NVSwitch, and PCIe
cards in four NVLink-bridged pairs below PCIe switches and two sockets;
edges labeled with the per-direction rates of the links table (drawn from
the datasheets, not from the five-GPU workstation sample). -->

### Peer-to-Peer, Copy Engines and NUMA
:label:`subsec_lm_hw_p2p`

An edge in the graph is a possibility. Whether bytes take it is decided by
software, and three decisions matter.

The first is *peer-to-peer access*: one GPU reads or writes the memory of
another directly, across PCIe or NVLink, and the bytes never touch host
memory. NVIDIA's name for it is GPUDirect peer-to-peer. The driver grants it
pair by pair, and the second matrix of our opening cell is its answer. On
the box the answer is no for every pair. The driver then *stages* a copy
from one card to another: the source card writes the bytes into a buffer in
host memory over its own PCIe link, and the target card reads them from
there over its link. This is the highlighted path of
:numref:`fig_pcie_topology`, up one link, through host memory and down
another. Remember the word. Every transfer that we measure on the box is
staged.

The same permission exists for network cards. With GPUDirect RDMA, for
remote direct memory access, a NIC reads GPU memory directly and sends it to
another server, again without a stop in host memory. The path is short only
if the NIC sits below the same PCIe switch as its GPU, `PIX` or `PXB` in the
matrix. The eight-GPU sample shows what happens otherwise: its two NICs are
`PXB` to two of the GPUs and `SYS` to the other six.

The second decision is where a process runs. On a server with several NUMA
nodes, a process on one node that feeds a GPU attached to another stages its
data in memory on the wrong side, and every byte crosses the interconnect
between them. Pinning the process to the cores next to its GPU avoids this,
and the topology matrix lists those cores for every GPU. On the box every
GPU lists all 64 cores of the one node, and there is nothing to get wrong.

The third decision is who moves the bytes. A GPU has *copy engines*, small
units that transfer blocks of memory across PCIe or NVLink without occupying
a single SM, and a plain copy between devices is their work. A library may
instead move data with a kernel, whose threads on the SMs load bytes on one
side of a link and store them on the other. NCCL, the library behind every
all-reduce of :numref:`sec_multi_gpu_concise`, does so, as we saw there
:cite:`Hu.Shen.Bonato.ea.2025`: a kernel can add the arriving numbers to
its own while it moves them, which is what a reduction needs. Nothing
guarantees that the two ways are equally fast. On the box the difference
between them will turn out to be the largest effect we measure.

Whoever moves the bytes, a transfer has a fixed cost that does not depend on
its size: a call into the driver, a kernel to launch, two devices to
synchronize. For a small message the fixed cost is all there is. So one
number per edge will not do, and we need two.

## Link Measurements
:label:`subsec_lm_hw_measure_links`

The simplest model with two numbers is a straight line, and we have used it
once already. A transfer of $n$ bytes takes

$$
t(n) = \alpha + \frac{n}{\beta},
$$
:eqlabel:`eq_lm_hw_alpha_beta`

a latency $\alpha$ in seconds plus the bytes divided by a bandwidth $\beta$
in bytes per second. :numref:`subsec_lm_hw_host_link` fitted this line to
the host link, to a drive and to an object store. It is the
latency–bandwidth model :cite:`Hockney.1994`, which
:numref:`subsec_mg-accounting` applied to one all-reduce. That section
wrote $\beta_\textrm{link}$ for the time per byte, and our $\beta$ is its
inverse. The product of the two parameters is a size. A message of
$n_{1/2} = \alpha\beta$ bytes spends half of its time on the fixed cost
and travels at half of $\beta$. A message much smaller than $n_{1/2}$
costs $\alpha$ whatever its size, and only a message much larger sees the
bandwidth.

Two measurements at the two ends of the line give its parameters without
any fitting, and we begin with those, on the edges themselves, before any
collective operation. Every ordered pair of cards copies a buffer of 256
MiB with `copy_` from one device to the other, which is far above any
plausible $n_{1/2}$ and gives the bandwidth. For the latency the pair copies
4 bytes a hundred times in a row, and we divide the time by a hundred.
:citet:`Li.Song.Chen.ea.2020` measured every class of link on six servers in
this manner, and found that it matters which GPUs of a server a job is
given.

As everywhere in this chapter, the cell shows a recorded run on the box and
repeats a few points on your machine as a live check
(:numref:`subsec_lm_hw_measure`). The heat map has one cell per ordered
pair, labeled with its rate and its relation code. Three of the printed
lines belong to runs in which two copies go on at the same time, and we
come to them in a moment. A copy over one PCIe link cannot exceed the 31.5
GB/s of the table, and the cell asserts that none does.

```{.python .input #server-paths-gpu-matrix}
%%tab pytorch
mat = d2l.hw_gpu_matrix(nbytes=2**28)
d2l.plot_gpu_matrix(mat)  # GB/s per ordered pair, labelled by relation
host = links.loc['PCIe Gen 4 x16', 'gbs_per_dir']  # one host link, GB/s
assert not mat['peer'].any()  # S1: the driver refuses peer access
assert np.nanmax(mat['gbs']) < host  # every copy crosses two host links
```

Peer access is refused, so every one of these copies was staged. A pair
across the two bridges copies at 22 GB/s and a pair behind one bridge at
19.5. Compare both with the 25 GB/s of a pinned copy between host memory and
a single card (:numref:`subsec_lm_hw_host_link`): a copy between two cards
runs at 0.8 to 0.9 of the rate of a copy to one. That is better than one
might fear. The bytes cross two links, and a copy that went all the way up
before it started down would manage half the rate. The two legs must
therefore overlap in time, with the driver passing the buffer along in
pieces. NVIDIA's own test program, run with peer access disabled, reports
the same 19 to 22 GB/s.

Four bytes take 18 to 19 µs on every pair, as an average over a run of
copies that follow one another without a pause. A latency that is the same
wherever the bytes go is the cost of software and not of distance. With
$\alpha$ near 19 µs and $\beta$ near 22 GB/s, the half-bandwidth size
$\alpha\beta$ is about 400 kB: on this path a message of 400 kB costs twice
as much as a message of 4 bytes, and no more.

Now look at which pairs are slow. The matrix calls GPUs 0 and 1 closer to
each other than GPUs 0 and 2, with one host bridge between the former and
two between the latter. With peer access the closer pair would have the
shorter path. With staging it has the more crowded one. Both legs of its
copy pass through the same host bridge, one upward and one downward, while a
copy across the bridges uses each bridge for one leg only. The pair behind
one bridge is a tenth slower. On a staged machine, near in the matrix does
not mean fast.

What do two copies share when they run at the same time? Three runs ask
this, each with two copies of 256 MiB at once. Two copies that each stay
behind their own bridge move 35 GB/s together, nine tenths of twice 19.5,
so they hardly disturb each other. Two copies that both go from the first
bridge to the second move 28 GB/s together, which is less than two thirds
of twice 22. And one card that sends to two partners delivers 25 GB/s in
all, hardly more than the 22 it delivers to one: both copies leave through
the card's own link.

The second of these numbers puts a rate on the path that the datasheets
left empty. Staged traffic from one bridge to the other moves at about 28
GB/s in one direction. Which part of the path sets this rate, the
experiment does not say: the bytes climb through one bridge, cross the CPU
and descend through the other bridge, and the two copies load all three
alike. We write 28 GB/s on both empty edges for now, which amounts to
assuming that a bridge passes this much in each direction, whatever the
other direction is doing. The assumption will be tested before the section
ends, and it will not survive.

### Collectives on the Box
:label:`subsec_lm_hw_box_collectives`

So much for pairs. Training runs *collectives*, operations in which every
GPU of a group sends and receives at once. :numref:`tab_collectives` listed
the four that matter: the all-reduce, after which every GPU holds the sum
of what all of them had; reduce-scatter and all-gather, which are its two
halves; and the all-to-all, in which every GPU sends a different slice of
its data to every other GPU. NCCL implements them, and its companion
benchmark, nccl-tests, times them.

The benchmark reports two rates, and we need both. For a message of $S$
bytes per GPU that takes a time $t$, the *algorithm bandwidth* is $S / t$.
It falls as GPUs are added even when no link slows down, because each GPU
then exchanges a larger part of its message with others. The *bus
bandwidth* corrects for that. We used it for two cards in
:numref:`subsec_mg-accounting`, and here is where its factor comes from. It
multiplies the algorithm bandwidth by the number of bytes that the link of
each GPU carries per byte of the message. For $k$ GPUs,

$$
\textrm{bus bandwidth} \;=\; \phi\, \frac{S}{t},
\qquad
\phi =
\begin{cases}
2(k-1)/k & \textrm{for an all-reduce,} \\
(k-1)/k & \textrm{for the other three.}
\end{cases}
$$
:eqlabel:`eq_lm_hw_busbw`

The first factor is the traffic of the ring all-reduce of
:numref:`subsec_mg-ring`, in which every GPU sends $2(k-1)S/k$ bytes. In the
other three collectives a GPU sends or receives $(k-1)S/k$ bytes. The
definition is chosen so that a collective whose time is set by the GPUs' own
links reads as the rate of one link, for every operation and every $k$. Keep
the condition in mind. Bus bandwidth is a statement about links only when
every link carries the same load.

The same counting gives the time of a collective in the form of
:eqref:`eq_lm_hw_alpha_beta`. A ring all-reduce takes $2(k-1)$ steps, and in
each step every GPU passes $S/k$ bytes to its neighbor. With a latency
$\alpha$ per step it takes $2(k-1)\bigl(\alpha + S/(k\beta)\bigr)$: the
fixed cost grows with the number of steps, and the slope is $\phi / \beta$.
All-gather, reduce-scatter and an all-to-all through a switch take $k - 1$
such steps. A binary tree reaches all GPUs in $\lceil \log_2 k \rceil$
levels, up and down, and sends the whole message over every hop: fewer
steps and more bytes, which suits a message so small that its cost is
mostly $\alpha$. In the next cell `nccl_busbw_factor` is $\phi$, and
`coll_time` holds the three formulas. Which of them a library should pick
for a given message is the subject of :numref:`sec_lm_collectives`.

```{.python .input #server-paths-busbw-def}
%%tab pytorch
def nccl_busbw_factor(op, k):  #@save
    """Bus bandwidth over algorithm bandwidth (nccl-tests' convention): the
    bytes each GPU's link carries per byte of the message."""
    op = op.replace('_', '')
    if op == 'allreduce':
        return 2 * (k - 1) / k  # reduce-scatter, then all-gather
    if op in ('allgather', 'reducescatter', 'alltoall'):
        return (k - 1) / k
    if op in ('broadcast', 'reduce'):
        return 1.0
    raise ValueError(f'unknown collective {op!r}')

def coll_time(op, S, k, alpha, beta, algo='ring'):  #@save
    """Seconds for a collective of S bytes per GPU on k GPUs, alpha (s)
    per step, beta (bytes/s) per link and direction: a ring (direct for
    all-to-all on a crossbar), or algo='tree' for the binary-tree
    all-reduce (reduce up, broadcast down, the whole message per hop)."""
    op = op.replace('_', '')
    if op not in ('allreduce', 'allgather', 'reducescatter', 'alltoall'):
        raise ValueError(f'coll_time does not model {op!r}')
    if algo == 'tree' and op == 'allreduce':
        return 2 * math.ceil(math.log2(k)) * (alpha + S / beta)
    if algo != 'ring':
        raise ValueError(f'no {algo} {op} in this model')
    steps = 2 * (k - 1) if op == 'allreduce' else k - 1
    return steps * (alpha + S / (k * beta))  # S / k bytes per step
```

We sweep the message from 8 bytes to 256 MiB in three placements: the pair
of cards behind one host bridge, a pair across the two bridges, and all four
cards. Every placement runs the all-reduce and the all-to-all, and the four
cards run all-gather and reduce-scatter as well. The first calls of a run
include the setup of NCCL's connections, so each size is timed after
warm-up calls that are discarded. NCCL also reports how it connects the
cards when asked to log, and the first line of the output quotes its
answer. The plot shows the bus bandwidth of NCCL's default algorithm
against the message size, with a dashed line at the rate of one pinned host
copy.

```{.python .input #server-paths-nccl-sweeps}
%%tab pytorch
nccl = d2l.nccl_sweeps('box')
d2l.plot_nccl(nccl, host_link=d2l.hw_box_log('box-storage'))
```

The transport between the cards is `SHM`, shared memory: since peer access
is refused, NCCL lets the cards meet in a buffer in host memory. On the left
of the plot every curve rises in proportion to the message size, which is
what a fixed time per message looks like. On the right every curve is flat,
at 2 to 4 GB/s. The dashed line marks one pinned copy between host memory
and a card, the 25 GB/s of :numref:`subsec_lm_hw_host_link`, and the staged
copies of the heat map ran below it. On the same wires, between the same
cards, a collective moves bytes six to ten times more slowly than a plain
copy. This is the 2.4 GB/s of :numref:`sec_multi_gpu_concise` again, now
for every placement and operation, and the plot adds what one number could
not say: the wire is not what limits NCCL on this machine.

Before we ask what does, let us put numbers on the curves, one $\alpha$ and
one $\beta$ for each collective and placement. This time we have a whole
sweep of sizes for each of them, and we fit. The tool is `fit_alpha_beta` of
:numref:`subsec_lm_hw_host_link`, a weighted least-squares fit of
:eqref:`eq_lm_hw_alpha_beta` in which a point with time $t$ has the weight
$1 / t^2$. The weights matter. Our messages run from 8 bytes to 256 MiB and
their times from microseconds to a tenth of a second, so an unweighted fit
would attend to the few largest messages and return noise for $\alpha$.
With these weights the relative error of every point counts alike (exercise
:exref:`ex_lm_hw_paths-fit`).

Two parameters are a bold summary of a path that contains a driver, page
tables, staging buffers and caches. We should expect the line to fail
somewhere, and it fails here. The curves are not the straight lines of
:eqref:`eq_lm_hw_alpha_beta`. The bus bandwidth rises to a peak at messages
of about a megabyte and then settles on a lower plateau, so that one line
through all sizes would report a rate that the large messages do not reach.
The large copies of :numref:`subsec_lm_hw_host_link` did not lie on one
line either, and we do here what we did there: we fit in two pieces. The
latency $\alpha$ comes from `fit_alpha_beta` on the messages of up to 64
KiB, and $\beta$ is the median rate of the messages of 4 MiB and more,
stated in the convention of bus bandwidth so that it reads as the rate of a
link. The intervals in the table are 95% intervals over three separate
processes. They say how well a run repeats, and nothing about how well a
line fits.

```{.python .input #server-paths-fits}
%%tab pytorch
ab = d2l.fit_collectives(nccl, alpha_below=2**16, plateau_from=2**22)
d2l.show_fits(ab)
pairs = ab.loc[('all_reduce', 2)].beta / 1e9  # GB/s: PHB and NODE pairs
assert ((pairs > 1) & (pairs < 5)).all()  # S2: a few GB/s on either pair
assert ((ab.alpha > 1e-6) & (ab.alpha < 1e-3)).all()  # S5: microseconds
```

Read the columns in turn. The latencies are tens of microseconds, between 13
and 37 µs, of the same order as the 19 µs of a 4-byte copy. Each is the
fixed cost of a whole collective. The formulas above want a latency per
step, which is this $\alpha$ divided by the number of steps of a ring,
$2(k-1)$ for an all-reduce; the fits carry it as `alpha_step`. The
half-bandwidth sizes count bytes of the message, so they are $\alpha$ times
the algorithm bandwidth $\beta / \phi$. They lie between 30 and 110 KiB. A
message of a few kilobytes costs a collective on this machine its latency
and little else, and at 30 to 110 KiB the latency and the bytes cost the
same.

The plateaus fall into two groups. Everything that runs on four cards, and
everything on the pair behind one bridge, settles between 2.2 and 2.4 GB/s.
The pair across the bridges reaches 3.5 GB/s for the all-reduce and 3.1 for
the all-to-all. The pair that the matrix calls closer is the slower one
again, now by a factor of 1.5 for the all-reduce, and the intervals of the
two pairs are far apart. Three experiments agree on the order: the staged
copies above, these collectives, and the runs of the next cell. A host
bridge that both directions of a pair's traffic have to share is consistent
with all three.

What holds the plateau down? In :numref:`sec_multi_gpu_concise` we met a
suspect and a way to question it. The suspect is the way NCCL moves the
bytes: its kernels load and store through the shared buffer with threads on
the SMs, whereas the plain copy was done by the copy engines. The way to
question it is an undocumented setting, `NCCL_SHM_USE_CUDA_MEMCPY=1`, which
makes the shared-memory transport use the copy engines as well, and which
made a bare all-reduce four to five times faster there. We repeat that
experiment on one pair of each kind, with a message of 256 MiB, because two
pairs can tell us something that one could not: whether the gap between
them belongs to NCCL or to the path.

```{.python .input #server-paths-copy-engine}
%%tab pytorch
ce = d2l.copy_engine_effect(nbytes=2**28)  # one pair per relation class
assert (ce.knob / ce.default > 2).all()  # S3: copy engines, not the link
```

The setting multiplies the bus bandwidth by about five on both pairs: from
2.4 to 11.5 GB/s behind one bridge, and from 3.7 to 19.8 GB/s across the
bridges. (The 3.5 GB/s of the table is the median over the sizes from 4
MiB, and the plateau is not quite flat: at 256 MiB alone this pair reads
3.7.) With the copy engines at work, the all-reduce across the bridges
comes within a tenth of the 22 GB/s of a plain copy. This is the one
experiment of the section that changes a cause and watches the effect, and
its result is clear. The plateau of the default path is set by the
SM-driven copy through shared memory, and the PCIe links had most of their
capacity to spare.

The second pair is what this section adds to the experiment. The gap
between the two pairs does not close when NCCL's kernels are taken out of
the way. It widens to a factor of 1.7. The slowness of the pair behind one
bridge therefore belongs to the path and not to NCCL.

It would be pleasant to end by recommending the setting. We cannot. With the
version of PyTorch that this book uses, it deadlocks distributed training
when an all-reduce overlaps with the backward pass
(:numref:`sec_multi_gpu_concise`). Treat it as an instrument that shows
where the time goes, and never as a setting for a training job. The fits
of the table are stored with the recorded run, and later sections of this
chapter read them with `d2l.box_alpha_beta` wherever a formula needs the
link of the box.

## Bisection and the All-to-All
:label:`subsec_lm_hw_bisection`

So far we loaded one pair at a time, or let NCCL load all cards without
asking which edge suffered. A collective loads many edges at once, and its
time is set by the busiest of them. Which edge that is depends on the
collective and on the graph, and for one collective, the all-to-all, it
depends on the graph very much. General graphs are awkward to study. Let us
therefore start with the simplest one, and then spoil it in the simplest
way.

The simplest graph is a *crossbar*: $k$ GPUs, each with one link of rate
$\beta$ per direction into an ideal switch, which connects any sender to any
receiver without interference from the others. A server with NVSwitch is
built to be one. In an all-to-all of $S$ bytes per GPU, every GPU sends
$S/k$ bytes to each of the $k-1$ others. Its link carries $(k-1)S/k$ bytes
out and as many in, and the operation takes $(k-1)S/(k\beta)$. The ring
all-reduce moves twice as many bytes over each link and takes twice as
long. Both have the bus bandwidth $\beta$, as the definition intended.

Now split the GPUs into two groups of $k/2$. Each group hangs below a switch
of its own, and each switch has a single *uplink* of rate $\beta_u$ per
direction, through which all traffic to and from the other group must pass.
This two-level tree is the box, if we read its host bridges as the switches.
It is also a server whose GPUs sit below two PCIe switches and, one level
up, a pair of servers joined by a network.

What does each collective send over an uplink? Take the ring first, and let
the GPUs of a group be neighbors in it. Then only two of its $k$ edges join
the groups, one in each direction, and an uplink carries what one edge of
the ring carries: $2(k-1)S/k$ bytes each way, the load that every GPU's own
link has anyway. As long as $\beta_u \geq \beta$, the ring does not notice
that the tree is there.

The all-to-all is another matter. Each of the $k/2$ GPUs of a group has
$S/k$ bytes for each of the $k/2$ GPUs of the other group, and all of them
leave through one uplink:

$$
\frac{k}{2} \cdot \frac{k}{2} \cdot \frac{S}{k} \;=\; \frac{kS}{4}
\quad \textrm{bytes per direction.}
$$

The uplink needs at least $kS/(4\beta_u)$ for these bytes. Dividing by the
time on the crossbar gives

$$
\frac{t_\textrm{tree}}{t_\textrm{crossbar}} \;\geq\;
\frac{k^2}{4(k-1)} \cdot \frac{\beta}{\beta_u}.
$$
:eqlabel:`eq_lm_hw_bisection`

For eight GPUs and an uplink as fast as the link of a GPU the factor is
$64/28$, about 2.3. For large $k$ it approaches $k/4$. The uplink's load
under a ring stays below $2S$ however many GPUs join, and its load under an
all-to-all grows in proportion to their number.

The quantity behind this result has a name. Cut a network into two halves
with equally many GPUs, in the way that severs the least capacity. The total
rate of the severed links is the *bisection bandwidth*. A crossbar has
$(k/2)\beta$, since every GPU of one half can send across at its full rate.
Our tree has $\beta_u$. An all-to-all sends half of every message across
such a cut, so the bisection bounds its time, whereas a well-ordered ring
crosses the cut on two edges however large the halves are. Of all
collectives the ring asks least of a topology, and the all-to-all asks
most.

`tree_link_loads` routes either pattern through such a tree, flow by flow,
and returns the bytes on every link in its busier direction. `pattern_time`
divides the bytes of each link by its rate and takes the largest quotient,
and `a2a_busbw_ratio` turns two such times into the ratio of bus bandwidths
that nccl-tests would report. The option `staged` describes a machine like
ours, in which even two GPUs of one group exchange bytes by way of host
memory, above the uplinks.

```{.python .input #server-paths-tree-loads-def}
%%tab pytorch
def tree_link_loads(k, groups, pattern, S=1.0, staged=False):  #@save
    """Bytes on each link of a two-level tree, its busier direction, when
    k GPUs (groups: the GPUs below each uplink) run pattern on S bytes per
    GPU: 'alltoall' (S / k to every other GPU) or 'allreduce' (a ring in
    the groups' order, 2 (k - 1) / k S over each ring edge). Keys 'GPU i'
    and 'uplink g'. staged: every byte passes through host memory above
    the uplinks, even between two GPUs of one group."""
    group = {i: gi for gi, grp in enumerate(groups) for i in grp}
    assert len(group) == k, 'groups must hold the k GPUs once each'
    if pattern == 'alltoall':
        flows = [(i, j, S / k) for i in group for j in group if i != j]
    elif pattern == 'allreduce':
        ring = [i for grp in groups for i in grp]
        flows = [(i, j, 2 * (k - 1) / k * S)
                 for i, j in zip(ring, ring[1:] + ring[:1])]
    else:
        raise ValueError(f'unknown pattern {pattern!r}')
    load = {}  # (link, direction): bytes
    for i, j, b in flows:
        hops = [(f'GPU {i}', 'up'), (f'GPU {j}', 'down')]
        if staged or group[i] != group[j]:
            hops += [(f'uplink {group[i]}', 'up'),
                     (f'uplink {group[j]}', 'down')]
        for hop in hops:
            load[hop] = load.get(hop, 0) + b
    out = {}
    for (link, _), b in load.items():
        out[link] = max(out.get(link, 0), b)
    return out

def pattern_time(k, groups, p, beta, beta_u, S=1.0, staged=False):  #@save
    """Seconds of pattern p on the two-level tree: the busiest link's
    bytes over that link's rate (bytes/s: beta for a GPU's link, beta_u
    for an uplink)."""
    loads = tree_link_loads(k, groups, p, S, staged)
    return max(b / (beta_u if link.startswith('uplink') else beta)
               for link, b in loads.items())

def a2a_busbw_ratio(k, groups, beta, beta_u, staged=False):  #@save
    """Predicted bus bandwidth of the all-to-all over the ring
    all-reduce's on a two-level tree (busbw = factor x S / time)."""
    busbw = {p: nccl_busbw_factor(p, k)
             / pattern_time(k, groups, p, beta, beta_u, staged=staged)
             for p in ('alltoall', 'allreduce')}
    return busbw['alltoall'] / busbw['allreduce']
```

We check the derivation for four and for eight GPUs, with an uplink as fast
as the link of a GPU. Expect an uplink load of $kS/4$ for the all-to-all and
of $2(k-1)S/k$ for the ring.

```{.python .input #server-paths-d2}
%%tab pytorch
for k in (4, 8):  # two groups of k / 2, one uplink each
    halves = [tuple(range(k // 2)), tuple(range(k // 2, k))]
    a2a = tree_link_loads(k, halves, 'alltoall')['uplink 0']
    ring = tree_link_loads(k, halves, 'allreduce')['uplink 0']
    print(f'k = {k}: uplink load {a2a:.2f} S (all-to-all), {ring:.2f} S '
          f'(ring); busbw ratio {a2a_busbw_ratio(k, halves, 1, 1):.3f}')
```

At eight GPUs the all-to-all puts $2S$ on the uplink and the ring $1.75S$,
as derived. The last number of each line needs a moment of thought. At
$k = 4$ the ring loads the uplink more than the all-to-all does, $1.5S$
against $S$, and yet the all-to-all is the one whose bus bandwidth drops, to
0.75 of the ring's. The reason is that bus bandwidth compares a collective
with its own load on the link of a GPU. The ring puts $1.5S$ on that link
and $1.5S$ on the uplink, so the uplink is no worse off than any other link.
The all-to-all puts $0.75S$ on the link of a GPU and $S$ on the uplink,
which is now the busiest link by a third. At $k = 8$ the uplink carries 2.3
times the load of a GPU's link, and the all-to-all reports 0.44 of the
ring's bus bandwidth although no link is slower than on the crossbar. This
is what the normalization hides. A bus bandwidth below the rate of the
links can mean a slow link, or a fast link that carries more than its
share.

Does the box behave like this tree? Its uplinks are the host bridges, on
which we wrote 28 GB/s in each direction, and the link of a GPU moves a
staged copy at 22 GB/s. There is a second candidate, however. Every byte is
staged through host memory, so even the two GPUs behind one bridge talk by
way of the bridge above them. Host memory is then the hub of a star, and
every flow climbs through one bridge and descends through one. And there is
a third. If neither the bridges nor the hub hold anything up, the box is a
crossbar. That makes three graphs, and we would like a measurement to
choose among them.

NCCL cannot choose. At 256 MiB its all-to-all reaches 0.94 of the bus
bandwidth of its all-reduce. The tree predicts 0.96, as the next cell
prints. The crossbar predicts 1.00 by construction, and so does the star,
in which the ring puts twice the bytes of the all-to-all on every link,
the factor of two that $\phi$ assumes. All three agree with the measurement,
which is to say that the measurement tests none of them. NCCL runs at a
tenth of the rate of these links and loads them alike under both patterns.

The staged copies do run at the rate of the links, so we let them stand in
for the collectives. `hw_staged_patterns` issues each pattern as simultaneous
copies of the right sizes: the all-to-all as twelve flows of $S/4$ bytes,
the ring as four flows of $1.5S$. The next cell prints, for $S$ of 256 MiB,
the time that the tree and the star predict beside the time measured, and
then NCCL's ratio.

```{.python .input #server-paths-bisection}
%%tab pytorch
groups = mat['groups']  # the GPUs behind each host bridge
k = sum(len(grp) for grp in groups)
beta = np.nanmedian(mat['gbs']) * 1e9  # one staged copy, bytes/s
conc = mat['concurrent'].set_index('pattern').gbs
beta_u = conc['two pairs across the bridges'] * 1e9  # a bridge, one way
S = 2**28  # bytes per GPU
flows = d2l.hw_staged_patterns(S=S)  # each pattern as concurrent copies
for p, name in (('alltoall', 'all-to-all'), ('allreduce', 'ring')):
    tree = pattern_time(k, groups, p, beta, beta_u, S)
    star = pattern_time(k, groups, p, beta, beta_u, S, staged=True)
    print(f'{name:>10}: tree {tree * 1e3:.0f} ms, star {star * 1e3:.0f} '
          f'ms, measured {flows.seconds[p] * 1e3:.0f} ms '
          f'({flows.gbs[p]:.0f} GB/s in all)')
    assert flows.seconds[p] > star  # S4: a shared resource, not a bridge
ratio = (d2l.busbw_at(nccl, 'alltoall', 'all', S)
         / d2l.busbw_at(nccl, 'all_reduce', 'all', S))
print(f'NCCL all-to-all / all-reduce busbw at {S / 2**20:.0f} MiB: '
      f'{ratio:.2f} (tree {a2a_busbw_ratio(k, groups, beta, beta_u):.2f})')
```

Both patterns take longer than either graph allows: 24 ms for the
all-to-all, where the tree predicts 10 and the star 14, and 39 ms for the
ring, against 18 and 29. The star was the pessimistic graph, and the box is
slower still. This is where the assumption of the edge list fails. A bridge
that passes 28 GB/s in each direction, whatever its other direction is
doing, cannot explain these times.

Look at the totals in the last column instead. The twelve flows of the
all-to-all move 33 GB/s in all and the four flows of the ring 42, and the
concurrent pairs earlier moved 25, 28 and 35. Whatever the pattern, the box
moves a few tens of gigabytes per second of staged copies in total, which
is what a budget shared by all of them would look like.

One observation narrows the search for that budget. Every staged byte
climbs through one bridge and descends through one. Let us therefore count,
for each bridge, the bytes of both directions together. In a symmetric
pattern each bridge then passes the total rate: 33 GB/s under the
all-to-all, 42 under the ring, and 35 for the two pairs that each stayed
behind their own bridge. A single copy behind one bridge uses its bridge
twice at 19.5 GB/s, which makes 39. The card that sent to two partners
loaded its bridge with about 37, if its two copies shared the 25 GB/s
evenly. That is five patterns between 33 and 42. A host bridge with one
capacity of 35 to 40 GB/s for its two directions together would produce all
five to within a tenth, and the slowness of the pair behind one bridge with
them. We have seen this capacity before. In
:numref:`subsec_lm_hw_host_link` two cards behind one bridge received 36
GB/s from host memory together, and in :numref:`subsec_lm_hw_offload_run`
the gradients and the weights of one card, which travel in opposite
directions, shared about as much.

It would not produce the sixth. The two copies across the bridges pass each
bridge in one direction only, and under this account they should reach 35
to 40 GB/s together. They reach 28. A second limit must therefore act on
them, at about 28 GB/s. Where does it sit? The copies of
:numref:`subsec_lm_hw_host_link` give a hint. Two cards behind one bridge
sent 27 GB/s to host memory together, where two cards behind different
bridges sent 45. Those copies ended in host memory and never descended
through a second bridge, so the limit seems to act on what two cards send
upward through the bridge that they share, and not on the crossing from one
bridge to the other. An account that needs two limits for six numbers is not
one to be proud of. It is the simplest that we have, and we have not tested
it against the other candidates, host memory and the driver's staging code
(exercise :exref:`ex_lm_hw_paths-budget`).

Whatever the budget turns out to be, the flows of a pattern behave as if
they all drew on it, wherever they start and end. A pattern then costs
roughly its total bytes divided by one shared rate, and the ring, which
moves $6S$ in all where the all-to-all moves $3S$, is the slower of the
two. On the box the all-to-all is limited by everything at once, since
there is no cut that some flows cross and others avoid. A machine like that
has no bisection to speak of, and it cannot test
:eqref:`eq_lm_hw_bisection`. The counting behind the equation is exact, as
the check for four and eight GPUs showed. A measurement of it needs fast
links below a slower uplink, and we come to such a machine at the end of
the section.

The derivation also says which kind of training needs which kind of
machine. Data parallelism runs one all-reduce of the gradients per step. A
ring can serve it, and a ring crosses any cut twice, so data parallelism
tolerates a tree, a pair of bridges, even a network card. Under *expert
parallelism* the experts of a mixture of experts live on different GPUs,
and the activations of every token travel to the GPU that holds its expert
and back: two all-to-alls in every such layer, one out and one back
(:numref:`tab_collectives`). Their traffic across the middle of the machine
grows with the number of GPUs, and only a switch with full bisection
bandwidth carries it at the rate of the links.

<!-- Figure slot: fig_lm_hw_bisection: a crossbar next to a two-level tree
of two groups, with the load of the uplink under a ring all-reduce and
under an all-to-all written on it (2(k-1)S/k against kS/4, at k = 8). -->

## Placement and Faster Servers
:label:`subsec_lm_hw_paths_placement`

Two things remain. We have a graph with rates on its edges, and we have not
yet used it for the purpose it was drawn for, which is to decide what to
run where. And we have yet to meet a machine with a fast link.

### Parallel Axes inside a Server
:label:`subsec_lm_hw_axes_in_node`

The ways of dividing a model among GPUs are its *parallel axes*, which
:numref:`chap_lm_parallelism` develops, and the wiring of a server decides
which of them it can carry. Take the most demanding one first. Under tensor
parallelism every GPU holds a slice of each weight matrix
(:numref:`subsec_lm_hw_sweep_floor`), and the partial results of the slices
have to be added in every layer, by an all-reduce of the activations. For
4,096 tokens of Qwen3-8B, whose hidden vectors have 4,096 entries of two
bytes each in bf16, this is a message of 32 MiB per GPU. The next cell
computes the time of one such all-reduce from the fitted $\alpha$ and
$\beta$ of each placement on the box. Beside it stands the time of the
bytes alone at the per-direction rate of NVLink 3, a datasheet value that
we quote and have not measured, with no latency added.

```{.python .input #server-paths-tp-cost}
%%tab pytorch
cfg_8b = d2l.hw_config('Qwen/Qwen3-8B')
S = 4096 * cfg_8b.hidden_size * 2  # 4,096 tokens of activations in bf16
nv = links.loc['NVLink 3 (A100 SXM)', 'gbs_per_dir'] * 1e9
print(f'one all-reduce of {S / 2**20:.0f} MiB per GPU:')
for (op, k, path), fit in ab.loc[['all_reduce']].iterrows():
    box = coll_time(op, S, k, fit.alpha_step, fit.beta)
    print(f'  g = {k}, {path}: {box * 1e3:.1f} ms on the box, '
          f'{coll_time(op, S, k, 0, nv) * 1e3:.2f} ms at NVLink 3 rates')
```

One all-reduce takes 9.6 ms on the better pair of the box, 14 ms on the
other, and 21 ms on four cards. At the rate of NVLink it would take 0.11 to
0.17 ms, about a hundredth. One all-reduce is not the whole cost. Qwen3-8B
has 36 layers, and in the usual scheme of tensor parallelism every layer
runs two such all-reduces in its forward pass, one after the attention
block and one after the MLP :cite:`Shoeybi.Patwary.Puri.ea.2019`. A single
forward pass therefore waits about two thirds of a second for the links of
the box at its best placement, and about 8 ms at the rate of NVLink.

Is two thirds of a second much? Compare it with the arithmetic of the same
pass. A forward pass costs about two FLOPs per parameter and token
(:numref:`sec_scaling-laws`), which for the 8.2 billion parameters of this
model and 4,096 tokens is about 65 TFLOP. One card multiplies at no more
than about 160 TFLOP/s in bf16 (:numref:`sec_lm_accelerator_design`), so two
cards that shared the work would need at least 0.2 s each. The count is
rough, and it need not be fine. Two cards of the box under tensor
parallelism would spend at least as long waiting for their link as
computing, and up to three times as long. At the rate of NVLink the wait
would be a few percent of the computation.

The rule that follows is short. The axis whose collectives are the most
frequent and the largest goes on the fastest links. Tensor parallelism, with
two all-reduces in every layer, belongs inside a group of GPUs that NVLink
joins. Expert parallelism needs more than fast links, namely the bisection
of a switch. Data parallelism exchanges gradients once per step, and the
exchange can overlap with the backward pass, so it is the axis to send from
server to server. On the box no axis has a fast link. Even data
parallelism, the most tolerant of them, lost about a fifth of the
throughput of four cards to communication in
:numref:`sec_multi_gpu_concise`.

We can now answer the questions of the opening for a server that we have
never seen. Which of its GPUs exchange data quickly? Those that
`nvidia-smi topo -m` joins by `NV#`, provided that `nvidia-smi topo -p2p r`
grants peer access and that the transport in NCCL's log begins with `P2P`
where ours began with `SHM`. Read these three outputs before any benchmark,
and on a server with several NUMA nodes bind each process to the cores that
the matrix lists for its GPU. How much faster is quickly? By the datasheets
NVLink is an order of magnitude above the PCIe link of the same card, and
on the box the staged path of NCCL lay another order of magnitude below
PCIe. Does it matter for the job? For tensor and expert parallelism it
decides whether the job is worth running on that server at all. For data
parallelism it decides only how much is lost.

### The Same Measurements on an NVLink Server
:label:`subsec_lm_hw_paths_node`

Everything measured in this section was measured on a machine without a fast
link. The derivations concern machines that have one, and two of them are
planned: a server with eight A100 GPUs, and a pair of A100 PCIe cards joined
by an NVLink bridge. We have run neither yet. The cell below is ready for
their logs, and today it prints one status line for each, under the name
that the planned run has in our records.
<!-- campaign: lm-hw-node-p2p-v1 -->
<!-- campaign: lm-hw-t2pair-p2p-v1 -->

```{.python .input #server-paths-node-twin}
%%tab pytorch
for log in ('node-p2p', 't2pair-p2p'):
    d2l.show_fits(d2l.fit_collectives(d2l.hw_campaign_log(log)))
```

Before the logs exist we write down what they should show, and which result
would contradict each expectation. First, wherever peer access over NVLink
is in use, the fitted $\beta$ of a large all-reduce lies between 240 and
300 GB/s, that is, at 80% or more of the 300 GB/s per direction of
NVLink 3. The band has no upper half. A value
above 300 would point to an error in the measurement, since the links
cannot carry it. A value near the 2 to 4 GB/s of the box would mean that
peer access was off, and the capability matrix and NCCL's transport line
would show that before any wire is suspected. Second, if the recorded
topology of the eight-GPU server shows an NVSwitch, the server is a
crossbar, and the bus bandwidth of its all-to-all is close to that of its
all-reduce: a ratio near 1.

The third run is the interesting one, because we cannot say which way it
will go. Setting `NCCL_P2P_DISABLE=1` on that server makes NCCL stage
through host memory, as it does on the box, and two outcomes are possible.
If the path between the groups of GPUs is the bottleneck, and no faster
than the link of a GPU, the count of this section applies. For two sockets
with four GPUs each, :eqref:`eq_lm_hw_bisection` gives the all-to-all 0.44
of the bus bandwidth of the all-reduce. Should the recorded topology show
four NUMA nodes with two GPUs each, as the published sample does, the count
of exercise :exref:`ex_lm_hw_paths-uplinks` gives 0.58. A ratio near 1
would mean what it meant on the box: NCCL's own copy, or a budget that all
staged copies share, limits both patterns alike. The copy-engine setting
tells these last two apart, since it takes NCCL's kernels out of the path.

On the bridged pair, finally, the same all-reduce runs once over the bridge
and once with peer access disabled. If the host path of that machine
resembles ours, the two runs differ by about two orders of magnitude, as
the cell on tensor parallelism computed. Until the runs exist, no number of
the box stands in for one of an A100 server.

Whichever graph the eight-GPU server turns out to have, the graph ends at
the sheet metal. The training state of a large model does not fit eight
cards, and then some collective has to leave the server through a network
card, over a link far slower than NVLink. Which collective can afford
that, and how the network beyond the NIC is built, is the subject of
:numref:`sec_lm_networks`.

## Summary

A server is a graph of GPUs, switches, host bridges and CPU sockets, and
three outputs describe it before any benchmark runs: `nvidia-smi topo -m`
prints the graph as a matrix of relation codes, `nvidia-smi topo -p2p r`
says which pairs may address each other, and NCCL's log names the transport
that a collective uses. Every edge has a latency $\alpha$ and a bandwidth
$\beta$ per direction; PCIe rates follow from lanes and coding (31.5 GB/s
for 16 lanes of the fourth generation), whereas vendors quote NVLink with
both directions added, an order of magnitude above PCIe. On the box, whose
driver refuses peer access, a copy between two cards is staged through host
memory at 19.5 to 22 GB/s, and NCCL's collectives settle at 2 to 4 GB/s. A
setting that hands NCCL's copies to the copy engines multiplies a bare
all-reduce by about five, so the default path is limited by its SM-driven
copy and not by the link. Between two groups of GPUs a ring all-reduce puts
$2(k-1)S/k$ bytes on an uplink and an all-to-all $kS/4$, which is why
expert parallelism needs a switch with full bisection bandwidth, tensor
parallelism the fastest links, and data parallelism only a tree. The box
cannot test this count, because its staged copies behave as if they drew on
one budget of a few tens of GB/s whatever the pattern; what an NVLink
server will show is stated as predictions that two runs will settle.

## Exercises

1. **The weighted fit.** We fit $t = \alpha + \gamma n$ with
   $\gamma = 1/\beta$ to measured points $(n_i, t_i)$ by minimizing
   $\sum_i w_i (t_i - \alpha - \gamma n_i)^2$.
    1. Derive $\alpha$ and $\gamma$ in closed form, in terms of the weighted
       means of $n$, $t$, $n^2$ and $nt$.
    1. Show that the weights $w_i = 1/t_i^2$ make the objective the sum of
       the squared relative errors. If the noise of a timing is
       proportional to the time itself, why are these the right weights?
    1. With a few lines of NumPy, generate exact times for $n_i = 2^i$
       bytes, $i = 3, \ldots, 28$, with $\alpha = 20$ µs and $\beta = 2$
       GB/s, multiply each by a random factor within 1% of one, and fit
       with unit weights and with $1/t_i^2$. Compare the errors of the two
       estimates of $\alpha$, and explain the difference from the closed
       form.
   :exlabel:`ex_lm_hw_paths-fit`

1. **A ring in the wrong order.** Four GPUs form the groups $\{0, 1\}$ and
   $\{2, 3\}$ of a two-level tree, and a ring all-reduce visits them in the
   order 0, 2, 1, 3.
    1. How many edges of the ring join the groups, and how many bytes per
       direction does an uplink carry? Compare with the $1.5S$ of the ring
       in the order of the groups.
    1. Generalize to $k$ GPUs in a ring that alternates between the two
       groups. How fast must the uplink be, in units of $\beta$, for this
       ring to run as fast as the well-ordered one?
    1. `tree_link_loads` takes the ring's order from `groups`. Change it to
       accept an order of its own and confirm both results. What does a
       library have to know about a machine in order to choose the order
       itself?
   :exlabel:`ex_lm_hw_paths-ring-order`

1. **Uplinks for an all-to-all.** Let $k$ GPUs be divided into $g$ groups of
   equal size, each below one uplink of rate $\beta_u$, and let all uplinks
   meet in an ideal switch.
    1. Show that an all-to-all of $S$ bytes per GPU puts
       $(k/g)(1 - 1/g)\,S$ bytes per direction on an uplink. Check the
       cases $g = 2$ and $g = k$ against the text.
    1. How large must $\beta_u / \beta$ be for the all-to-all to run as on a
       crossbar? Evaluate it for $k = 8$, $g = 2$ and for $k = 64$, $g = 8$.
    1. Let $\beta_u = \beta$. Which fraction of the bus bandwidth of a ring
       in the order of the groups does the all-to-all report for $k = 8$
       and $g = 4$? Compare with the 0.44 of two groups.
    1. Which uplink rate does a ring in the order of the groups need? What
       does the difference say about where a machine built for data
       parallelism alone can save money?
   :exlabel:`ex_lm_hw_paths-uplinks`

1. **A mesh in place of a switch.** By AMD's datasheet, each of the eight
   MI300X chips on a board has seven links of 64 GB/s per direction, one to
   each of the other chips.
    1. Compute the time of an all-to-all of $S$ bytes per chip over the
       direct links, and compare it with a crossbar that gives every chip
       one link of 448 GB/s.
    1. A ring all-reduce uses one outgoing link per chip. Compute its time
       and the bus bandwidth that a benchmark would report for it.
    1. Describe an all-reduce in two steps that uses all seven links of
       every chip at once, and compute its time and its bus bandwidth. Which
       of the two algorithms reports the 448 GB/s of the links table?
   :exlabel:`ex_lm_hw_paths-mesh`

1. [code] **Pinning.** Write a function that times `dst.copy_(src)` for 256
   MiB between two GPUs, synchronizing both devices before each reading of
   the clock.
    1. On a machine with several NUMA nodes, which pairs do you expect to
       slow down when `numactl --cpunodebind` and `--membind` bind the
       process to the node farthest from them? Read the answer off the CPU
       Affinity and NUMA Affinity columns of `nvidia-smi topo -m` before
       you measure.
    1. On a machine with one NUMA node, such as the box, the same binding
       should change no rate. Say why, and say what it would tell you if
       one changed all the same.
   :exlabel:`ex_lm_hw_paths-pinning`

1. [code] **Where the budget sits.** The text offers three places for the
   budget that the staged copies seem to share: a host bridge whose two
   directions share one capacity, host memory, and the driver's staging
   code.
    1. Two GPUs behind one host bridge copy to each other at the same time,
       0 to 1 and 1 to 0. Use the numbers of this section to predict the
       total rate if a bridge has one capacity for both directions
       together. Predict it again if the two directions are independent
       and each passes at least the 28 GB/s that we measured from one
       bridge to the other. If you have such a machine without peer access,
       measure.
    1. `hw_staged_patterns` issues all flows of a pattern from one Python
       process, with one thread and one stream per flow. Time the
       all-to-all pattern in that way and again with one process per source
       GPU, started together. Does the total rate change?
    1. What would each outcome of the two experiments tell you about the
       three candidates?
   :exlabel:`ex_lm_hw_paths-budget`

1. **Before blaming the wire.** A colleague reports that an all-reduce
   between two data-center GPUs joined by an NVLink bridge runs at 3 GB/s of
   bus bandwidth.
    1. The three outputs that the text reads before any benchmark all look
       right: the matrix shows `NV#` for the pair, peer access is granted,
       and NCCL's transport begins with `P2P`. Name two properties of the
       benchmark itself that still produce 3 GB/s on a healthy link, and
       say how you would rule each out. (Compute $n_{1/2}$ for a latency
       of 20 µs and the rate of the bridge.)
    1. Peer access over PCIe can also be prevented outside the GPU driver,
       by the IOMMU or by the access control services (ACS) of a PCIe
       switch, which redirect traffic between two devices upstream, to the
       root of the PCIe tree. Find out how your system reports each, and
       explain why either makes a healthy link look like a slow one.
    1. Name two properties of a shared or rented host that change such a
       measurement although nothing is wrong with any link.
   :exlabel:`ex_lm_hw_paths-check-first`

1. **A ring for bridged pairs.** A server holds eight PCIe cards in four
   pairs. NVLink bridges give 300 GB/s per direction inside a pair, and
   every other path runs at about 20 GB/s.
    1. Show that a ring through all eight GPUs contains at least four slow
       edges, and that they set its time. What does the ring gain from the
       bridges?
    1. Design an all-reduce in three stages: within the pairs over the
       bridges, among one GPU of each pair over the slow paths, and back
       over the bridges. Count its steps and the bytes on a slow path, and
       compare both with the single ring.
    1. This part is open, and it needs such a server. Compare your design
       with what NCCL chooses there; its log prints the order of its rings
       and the shape of its trees.
   :exlabel:`ex_lm_hw_paths-bridged-ring`

<!-- slides -->

::: {.slide}
::: {.cover}
[Dive into Deep Learning · §22.5]{.kicker}

Data Paths inside a Server<br>**topology matrix · links and rates · peer-to-peer and staging · latency and bandwidth · bus bandwidth · bisection**
:::
:::

::: {.slide title="One Set of Wires, Three Rates"}
[The question]{.kicker}

Four RTX 4090 cards in one PCIe server (*the box*), as measured earlier in
this book:

- **The link, by its specification:** PCIe Gen 4 with 16 lanes, 31.5 GB/s
  per direction.
- **A pinned copy** between host memory and one card: about 25 GB/s.
- **NCCL's all-reduce** of gradients between the cards: about 2.4 GB/s.
- Where does the factor of ten between the last two go? And the next server
  is wired differently: which of its GPUs talk fast, and which collective
  operation suffers on which wiring?

::: {.d2l-note}
The idea: a server is a graph. Each edge has a latency and a bandwidth, and
a collective is as slow as the busiest edge it loads.
:::
:::

::: {.slide title="The Machine Describes Itself" layout="tall-output"}
[nvidia-smi topo]{.kicker}

`topo -m` prints what lies between every pair of devices, and `topo -p2p r`
whether one GPU may read the memory of another.

@!server-paths-topology

::: {.d2l-note}
The box: two pairs of cards, and `CNS` ("chipset not supported") for every
pair. The two samples were posted by users and were not measured here.
:::
:::

::: {.slide title="Relation Codes, from Near to Far"}
[Reading the matrix]{.kicker}

| code | the path between two devices traverses | in the graph |
|---|---|---|
| `NV#` | a bonded set of # NVLinks | a direct edge, or a switch if every pair has it |
| `PIX` | at most a single PCIe bridge | below one PCIe switch |
| `PXB` | several PCIe bridges, no host bridge | below one PCIe switch tree |
| `PHB` | a PCIe host bridge | below one host bridge of a CPU |
| `NODE` | two host bridges of one NUMA node | on one NUMA node |
| `SYS` | the interconnect between NUMA nodes | on two NUMA nodes: two sockets, or two parts of one |
:::

::: {.slide title="PCIe Rates Are Computed, NVLink Rates Transcribed" layout="tall-output"}
[A rate for every edge]{.kicker}

PCIe Gen 4: 16 lanes at 16 Gb/s, 128 data bits in every 130, so
$16 \times 16 \times \tfrac{128}{130} / 8 = 31.5$ GB/s per direction.

@!server-paths-links-table

::: {.d2l-note .warn}
Vendors add both directions. One transfer sees the first column.
:::
:::

::: {.slide title="A Chip's Link Total Is Not a Pair's Rate"}
[Reading the links table]{.kicker}

The sum over a chip's links is a property of the chip. What a pair of chips
sees is a property of the graph. Rates per direction, quoted from datasheets
and not measured here:

| machine | links per chip | one pair alone | a chip to all its partners |
|---|---|---|---|
| A100 SXM behind NVSwitch | 12 NVLinks to the switch | 300 GB/s | 300 GB/s, divided among them |
| A100 PCIe with a bridge | 12 NVLinks to one partner | 300 GB/s | 300 GB/s to the partner, PCIe to the rest |
| MI300X board | 7 links, one per partner | 64 GB/s | 448 GB/s |
:::

::: {.slide title="The Box as a Graph"}
[From codes to edges]{.kicker}

`PHB` puts two cards below one host bridge, `NODE` puts the bridges on one
CPU, and each PCIe edge gets its rate from the table.

@!server-paths-graph

::: {.d2l-note}
Two edges have no rate: no datasheet says how fast a CPU moves bytes between
two of its own host bridges. They have to be measured.
:::
:::

::: {.slide title="Three Decisions That Software Makes"}
[An edge is only a possibility]{.kicker}

- **Peer-to-peer access.** One GPU reads another's memory directly. If the
  driver refuses, a copy is *staged*: up one PCIe link, through a buffer in
  host memory, down another link.
- **Where the process runs.** A process on the wrong NUMA node stages its
  data across the interconnect between nodes. The box has one node.
- **Who moves the bytes.** Copy engines move blocks without using an SM. A
  kernel moves them with SM threads, and can add while it moves, which is
  what NCCL does.

::: {.d2l-note .warn}
A NIC needs the same permission (GPUDirect RDMA) and should sit below the
same PCIe switch as its GPU. Read the capability matrix before any timing.
:::
:::

::: {.slide title="Two Numbers per Edge: Latency and Bandwidth"}
[The model]{.kicker}

A transfer of $n$ bytes takes a fixed time plus the bytes over a rate:

$$t(n) = \alpha + \frac{n}{\beta}$$

- **Half-bandwidth size** $n_{1/2} = \alpha\beta$: half of the time is the
  fixed cost. Far below it a message costs $\alpha$, far above it $n/\beta$.
- **Fit** by least squares with weights $1/t^2$, so that every point's
  relative error counts alike over sizes from 8 bytes to 256 MiB.

::: {.d2l-note .rule}
Two parameters summarize a driver, page tables, buffers and caches. Expect
the line to fail somewhere, and look where.
:::
:::

::: {.slide title="Staged Copies between Every Pair of Cards"}
[Measured on the box]{.kicker}

::: {.cols .vc}
::: {.col}
- Peer access is refused: every copy goes through host memory.
- **Across the bridges:** 22 GB/s. **Behind one bridge:** 19.5 GB/s. A
  pinned copy to one card: about 25.
- **4 bytes:** 18 to 19 µs on every pair, so $n_{1/2}$ is about 400 kB.
- The pair that the matrix calls closer is slower, probably because both
  legs of its copy pass one host bridge (not tested).
:::

::: {.col .fig .big}
@!server-paths-gpu-matrix[out=2]
:::
:::
:::

::: {.slide title="Concurrent Copies Show What Pairs Share"}
[Two copies at once]{.kicker}

- Pairs that share only the CPU hardly disturb each other.
- Two copies from one bridge to the other share about 28 GB/s: a rate for
  the path that the datasheets left empty. Which part of the path sets it,
  a bridge or the CPU between the bridges, this experiment cannot say.

| two copies at the same time | together | of two copies alone |
|---|---|---|
| each pair behind its own bridge (0 to 1, 2 to 3) | 35 GB/s | nine tenths |
| both from one bridge to the other (0 to 2, 1 to 3) | 28 GB/s | under two thirds |
| one card to two partners (0 to 1, 0 to 2) | 25 GB/s | hardly more than one copy |
:::

::: {.slide title="Bus Bandwidth: a Collective Read as a Link"}
[What nccl-tests reports]{.kicker}

For $S$ bytes per GPU on $k$ GPUs in time $t$: algorithm bandwidth $S/t$,
which falls with $k$ even when no link slows down, and bus bandwidth
$\phi\, S/t$, with $\phi$ the bytes on each GPU's link per byte of message.

::: {.d2l-note .rule}
Bus bandwidth equals the rate of a link only when every link carries the
same load.
:::

| collective | $\phi$ | steps of a ring | time with $\alpha$ per step |
|---|---|---|---|
| all-reduce | $2(k-1)/k$ | $2(k-1)$ | $2(k-1)(\alpha + S/(k\beta))$ |
| all-gather, reduce-scatter | $(k-1)/k$ | $k-1$ | $(k-1)(\alpha + S/(k\beta))$ |
| all-to-all through a switch | $(k-1)/k$ | $k-1$ | $(k-1)(\alpha + S/(k\beta))$ |
:::

::: {.slide title="NCCL on the Box: 2 to 4 GB/s Where Copies Reach 22"}
[Collectives, 8 bytes to 256 MiB]{.kicker}

::: {.cols .vc}
::: {.col}
- Transport: `SHM`, a shared buffer in host memory, since peer access is
  refused.
- **Left:** bandwidth rises with the size, a fixed time per message.
- **Right:** every curve is flat at 2 to 4 GB/s.
- **Dashed:** one pinned host copy, about 25 GB/s. The wire does not limit
  NCCL here.
:::

::: {.col .fig .big}
@!server-paths-nccl-sweeps[out=2]
:::
:::
:::

::: {.slide title="Fits: One Latency and One Rate per Collective" layout="tall-output"}
[Two regimes]{.kicker}

The curves peak at about a megabyte and settle lower, so one line through
all sizes overstates the plateau. $\alpha$ is fitted up to 64 KiB, and
$\beta$ is the median rate from 4 MiB.

@!server-paths-fits

::: {.d2l-note}
Latencies are tens of µs for a whole collective. At $n_{1/2}$, 30 to 110
KiB of message, latency and bytes cost the same. The pair behind one bridge
is slower again, by 1.5 times.
:::
:::

::: {.slide title="The Copy Engines Recover a Factor of Five"}
[The one causal experiment]{.kicker}

`NCCL_SHM_USE_CUDA_MEMCPY=1` makes the shared-memory transport use copy
engines in place of SM loads and stores. A bare all-reduce of 256 MiB:

@!server-paths-copy-engine

::: {.d2l-note .warn}
The plateau is the SM-driven copy, not the link. The gap between the pairs
widens to 1.7 times, so it belongs to the path and not to NCCL. The setting
deadlocks distributed training at this book's PyTorch version: an
instrument, never a training setting.
:::
:::

::: {.slide title="Crossbar and Two-Level Tree"}
[Which edge is busiest?]{.kicker}

$k$ GPUs with links of rate $\beta$ into an ideal switch; then two groups
of $k/2$, each below one uplink of rate $\beta_u$.

- **Ring all-reduce:** $2(k-1)S/k$ bytes on a GPU's link. Two ring edges
  join the groups, so the uplink carries the same $2(k-1)S/k$.
- **All-to-all:** $(k-1)S/k$ bytes on a GPU's link, and on the uplink
  $\tfrac{k}{2} \cdot \tfrac{k}{2} \cdot \tfrac{S}{k} = kS/4$.

$$\frac{t_\textrm{tree}}{t_\textrm{crossbar}} \;\geq\; \frac{k^2}{4(k-1)} \cdot \frac{\beta}{\beta_u}$$

::: {.d2l-note .rule}
The ring's uplink load stays below $2S$. The all-to-all's grows with $k$: it
is bounded by the bisection bandwidth.
:::
:::

::: {.slide title="Uplink Loads in Numbers"}
[Checking the count]{.kicker}

Two groups of $k/2$ GPUs, the uplink as fast as a GPU's link.

@server-paths-d2

::: {.d2l-note}
At $k = 8$ the all-to-all reports 0.44 of the ring's bus bandwidth although
no link is slower: a fast link that carries more than its share.
:::
:::

::: {.slide title="The Box Has a Hub, Not a Bisection"}
[Tree, star or crossbar?]{.kicker}

Each pattern issued as simultaneous staged copies of 256 MiB per GPU, with
the times that a tree and a star through host memory predict:

- **NCCL's ratio cannot choose:** 0.94 measured, and the three graphs
  predict 0.96, 1.00 and 1.00.
- **The copies are slower than either graph allows,** and they total a few
  tens of GB/s whatever the pattern, as if they shared one budget.

@!server-paths-bisection

::: {.d2l-note}
Simplest account, untested: 35 to 40 GB/s through a bridge with both
directions counted, plus about 28 GB/s upward through one bridge.
:::
:::

::: {.slide title="What a Link Costs Tensor Parallelism"}
[One all-reduce of activations]{.kicker}

4,096 tokens of Qwen3-8B in bf16 are 32 MiB per GPU, and tensor parallelism
runs two such all-reduces in each of 36 layers of a forward pass.

@!server-paths-tp-cost

::: {.d2l-note}
The NVLink column is the bandwidth term at a quoted datasheet rate. Per
forward pass: about two thirds of a second on the box, about 8 ms at that
rate. Two cards compute the same pass in 0.2 s or more each.
:::
:::

::: {.slide title="Where Each Parallel Axis Goes"}
[Placement]{.kicker}

The axis with the most frequent and the largest collectives gets the
fastest links. On the box no axis has a fast link.

| axis | its collective | what it needs | where it goes |
|---|---|---|---|
| tensor parallelism | two all-reduces in every layer | the fastest links | inside a group joined by NVLink |
| expert parallelism | two all-to-alls in every expert layer | the bisection of a switch | behind NVSwitch |
| data parallelism | one all-reduce per step, overlapped | little: a ring crosses a cut twice | across servers |
:::

::: {.slide title="Pending: the Same on an NVLink Server"}
[Predictions to check]{.kicker}

Not run yet: one server with eight A100s, and two A100 PCIe cards with an
NVLink bridge. No number of the box stands in for theirs.

| quantity | prediction | what would contradict it |
|---|---|---|
| $\beta$ of a large all-reduce over NVLink | 240 to 300 GB/s per direction | a few GB/s: check peer access first; above 300: a measurement error |
| all-to-all against all-reduce, NVSwitch | bus-bandwidth ratio near 1 | a ratio well below 1 |
| the same with peer-to-peer disabled | 0.44 for two groups of four (0.58 for four of two) if the path between groups is the bottleneck | near 1: NCCL's copy or a shared budget limits both, as on the box |
| bridged pair, bridge against host path | about two orders of magnitude, if its host path resembles the box's | a small gap |
:::

::: {.slide title="Reading a Server You Have Not Seen"}
[Before any benchmark]{.kicker}

| step | read | what goes wrong otherwise |
|---|---|---|
| 1. Is there a fast link? | `nvidia-smi topo -m`: `NV#` between the pair | a job placed on a pair that only PCIe joins |
| 2. May the pair use it? | `nvidia-smi topo -p2p r` | every copy staged through host memory |
| 3. Does NCCL use it? | the transport in NCCL's log: `P2P`, not `SHM` | collectives at a few GB/s on a link of 300 GB/s |
| 4. Where does the process run? | the CPU and NUMA columns of `topo -m` | data staged on the far NUMA node |
| 5. Which axis goes where? | the graph, not the datasheet total | an all-to-all across a slow uplink |
:::

::: {.slide title="Check: Rates, Sizes and Uplinks"}
[Check]{.kicker}

1. What is the rate per direction of a PCIe Gen 5 x16 link, at 32 Gb/s per
   lane with the same encoding?
2. A path has $\alpha = 19$ µs and $\beta = 22$ GB/s. Below which message
   size is most of the time the fixed cost?
3. Sixteen GPUs form two groups of eight below uplinks as fast as their own
   links. How many bytes does an uplink carry under an all-to-all and under
   a ring?

::: {.fragment .fade-up}
::: {.d2l-note}
**Answers.** (1) $16 \times 32 \times \tfrac{128}{130} / 8 = 63$ GB/s.
(2) $\alpha\beta$, about 400 kB. (3) $kS/4 = 4S$ against
$2(k-1)S/k = 1.9S$.
:::
:::
:::

::: {.slide title="Summary: Reading and Measuring a Server"}
[Takeaways]{.kicker}

| question | answer | numbers |
|---|---|---|
| What is a server? | a graph, printed by `nvidia-smi topo -m` | codes `NV#` to `SYS` |
| What does an edge deliver? | a latency and a rate per direction | PCIe Gen 4: 31.5 GB/s; NVLink 3: 300 (quoted) |
| What if peer access is refused? | copies are staged through host memory | 19.5 to 22 GB/s; 18 to 19 µs |
| What limits NCCL on the box? | the SM-driven copy through shared memory | 2 to 4 GB/s; 5 times more with copy engines |
| Which collective needs a switch? | the all-to-all: $kS/4$ on an uplink | ring: below $2S$ |
| Can the box test this? | no: its staged copies behave as if they shared one budget | 24 and 39 ms against 10 to 29 predicted |
:::
