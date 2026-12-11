# Scale-Up Domains and Scale-Out Networks
:label:`sec_lm_networks`

Every measurement that we have taken in this chapter was taken inside one
machine: the box, as this chapter calls the four RTX 4090 cards in one PCIe
server on which this book is built (:numref:`fig_pcie_topology`). The
previous section drew such a machine as a graph and closed with a rule of
thumb: the way of splitting a model that talks most should get the fastest
links. A large model outgrows any single server, however, and the links that
leave a server are of another kind than the links within it. How much slower
are they? And how much does each way of splitting a model talk?

Let us see how quickly a model outgrows a server. Take a dense model with 70
billion parameters and ask only where its training state would live.
Mixed-precision training holds 16 bytes per
parameter (:numref:`sec_lm_workload_hardware`): weights and gradients in
bf16, a master copy of the weights in fp32, and the two moments of Adam in
fp32. A common training server of the A100 generation has eight cards with
40 GB each. As part of a cluster such a server is called a *node*. The cell
below counts the nodes that the state needs, and compares what one card can
send to its neighbors inside the node with what it can send to the world
outside.

```{.python .input #networks-imports}
%%tab pytorch
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

```{.python .input #networks-extras}
%%tab pytorch
import pandas as pd
```

```{.python .input #networks-opening}
%%tab pytorch
systems = d2l.systems_table()
a100 = d2l.chip_specs().loc['A100 SXM 80 GB']  # bf16 312 TFLOP/s, as 40 GB
cfg_70b = d2l.HW_SHAPES['dense-70b']
n_params = d2l.ServingModel(cfg_70b, a100).n_params()[0]
state = d2l.TrainStepModel.state['mixed16'] * n_params  # bytes
node = systems.loc['8 x A100 SXM 40 GB']
node_bytes = node.chips * node.hbm_gb_per_chip * 1e9
print(f'training state of the 70B model: {state / 1e12:.2f} TB')
print(f'8 x A100 40 GB nodes to hold it: {math.ceil(state / node_bytes)} '
      f'({node_bytes / 1e9:.0f} GB each)')
print(f'NVLink / NIC per direction: {node.up_gbs_dir:.0f} / '
      f'{node.scaleout_gbs_per_chip:.0f} GB/s = '
      f'{node.up_gbs_dir / node.scaleout_gbs_per_chip:.0f}x')
```

The state alone comes to 1.13 TB. Three nodes cannot hold it, so the job
occupies four before it has stored a single activation. Inside a node the
cards exchange data over NVLink at 300 GB/s in each direction. The way out
of the node is one network card per GPU that carries 25 GB/s, a twelfth of
that. However we split the model, some of its traffic has to leave the node.

A cluster, then, has two networks. One moves hundreds of gigabytes per
second between the chips of a small group, the other tens of gigabytes per
second between the groups. The idea of this section is that the border
between the two decides the layout of a training job. Each way of splitting
a model over chips (:numref:`subsec_mg-splitting`) exchanges a countable
number of bytes for every FLOP it computes, and that number says on which
side of the border the split can live. We describe each network by the few
numbers that matter, ask what a single machine can measure of one, and then
count what each way of splitting a model sends.

## Scale-Up Domains
:label:`subsec_lm_hw_scaleup`

A *scale-up domain* is a set of chips in which every chip reaches every
other over dedicated links of hundreds of gigabytes per second, without
passing through a network card. The name records how such a system grows:
up, by making one machine larger. For years the machine was the node of the
opening, eight GPUs on one board joined by NVLink
switches (:numref:`subsec_hw-interconnects` quoted NVLink's rates). Recent
systems extend the domain from a board to a rack and beyond.

For the purposes of this section three numbers describe a domain: how many
chips it joins, how many bytes per second one chip can send to the others,
and how much memory the chips hold together. The first says how many chips
of a split can sit on fast links. The second is the link rate in every
formula below. The third says which models fit without leaving the domain.
Everything else on a vendor's page can be forgotten for now.

The second number needs care. Vendors add both directions of a
link (:numref:`sec_lm_server_paths`), as if the capacity of a road were its
northbound and its southbound traffic combined, while a chip that sends a
gradient to its neighbor uses one direction. All rates in this section are
therefore per direction, and where a source gives the sum we halve it.

`systems_table` loads a table with one row per system, transcribed in
November 2026 from the vendor's page that the row names. Every row is quoted
except the last, the box, which is measured. The first three columns are our
three numbers. The fourth, the rate of the network cards of one chip,
belongs to the next subsection, and the power of a node or rack to the last
section of this chapter.

```{.python .input #networks-systems}
%%tab pytorch
d2l.show_table(systems[list(d2l.SYSTEMS_SHORT)], headers=d2l.SYSTEMS_SHORT)
```

Read the table for two trends and not row by row. The first is in the nodes
of eight chips. From the A100 node of the opening to the HGX H100 and the
HGX B200 the rate per direction went from 300 to 450 to 900 GB/s and the
memory of a domain from 0.32 to 0.64 to 1.44 TB, while the domain stayed at
eight chips. (A server can hold eight cards and still be a smaller domain:
the A100 cards with PCIe connectors in the second row are joined in pairs by
NVLink bridges, which makes domains of two.)

The second trend is the rack. The two NVL72 racks put 72 GPUs on one fabric
of NVLink switches, at the rate of the node or above it. AMD's Helios joins
72 accelerators by UALink, an open standard for such links, carried over
Ethernet switches, and the Trn3 UltraServer of AWS joins up to 144 chips
through a switch of its own. The domain grew ninefold and its links did not
get slower. The 1.13 TB of training state that needed four A100 nodes would
occupy less than a tenth of the 13.4 TB of a GB200 NVL72, and no byte of
that job would have to cross a network card.

A blank cell means that the source does not state the number, and we did not
guess one. The page of the Trn3 UltraServer gives no rate for its
interconnect. AMD states a single figure for a whole Helios rack, 260 TB/s,
which we divided by its 72 chips and halved like the NVLink figures. The row
of UALink 1.0 is the specification itself, which allows 1,024 accelerators
in a domain, and not a machine.

The TPU pod is built differently. No packet switch stands between its
chips. Every chip has six links to its neighbors in a three-dimensional
torus, which is assembled from cubes of $4 \times 4 \times 4$ chips. Optical
circuit switches, which connect whole fibers and route no packets, join the
cubes into a pod :cite:`Jouppi.Kurian.Li.ea.2023`. The generation in the
table reaches 9,216 chips. A torus makes a very large domain out of short
links, but most pairs of chips are not neighbors, and a message between
distant chips passes through the chips in between.

What, then, is the rate of a chip in a torus? A group of chips that lies
along one axis reaches its neighbors over the two links of that axis, and
this is the 200 GB/s of the table. A group that spans two or three axes uses
their links at once. The number in the table is thus a convention, and a
cautious one. We shall meet its consequences.

The box closes the table with about 2.4 GB/s, which is the rate of a
software path and not of a wire. It is the bus bandwidth of NCCL's
all-reduce on all four cards, the rate per card at which the collective
moves its bytes, measured in :numref:`sec_lm_server_paths`, where every byte
between two cards is staged through host memory. It lies two orders of
magnitude below the slowest NVLink of the table, and the calculator at the
end of this section treats it like any other row.

## Scale-Out Networks
:label:`subsec_lm_hw_scaleout`

Past the edge of a domain a system grows *out*: more nodes of the same kind,
joined by network cards (NICs), cables and switches. This is the *scale-out
network*. Training nodes carry one NIC per GPU. On the A100 node each is a
port of 200 Gb/s, the 25 GB/s of the table. The H100 and B200 generation
doubled the port to 400 Gb/s, and the newest racks carry several times that
per chip. Compare the scale-out column of the table with the scale-up
column. In every row that states both, a chip sends between 6 and 18 times
faster into its domain than out of it.

A fast port is of little use if every message has to pass through the
operating system. The technique that avoids this is *remote direct memory
access* (RDMA), which :numref:`subsec_lm_hw_p2p` met as a permission for a
network card to read the memory of a GPU. The card of the sender places the
bytes directly into the memory of the receiving process, and the kernel of
neither machine handles them. RDMA is defined by what it removes, and what
it removes can be measured on a single machine, as we shall see shortly.

Two kinds of network offer RDMA. InfiniBand was built for supercomputers. A
sender on an InfiniBand link transmits only when the receiver has announced
free buffer space, so the network never drops a packet for lack of room.
InfiniBand gives its generations letters: HDR is the port of 200 Gb/s on the
A100 node and NDR the one of 400 Gb/s, and both names appear in the outputs
below. RoCE, RDMA over Converged Ethernet, runs the same transport over
Ethernet, which does drop packets when a buffer overflows and has to be
configured so that it does not. For the practitioner the difference shows
up there: a first bandwidth test on RoCE that fails or crawls is more often
a matter of settings than of a broken cable.

What does one message between two nodes cost? Follow $S$ bytes from a GPU in
one node to a GPU in another. They pass through software and a NIC at each
end, through every switch on the path and along the cables, and the bytes
themselves need $S / \beta$ to pass a port of bandwidth $\beta$. The cable
is the term to forget: light in a fiber needs 5 ns per meter, so thirty
meters of cable cost 150 ns. The term $S / \beta$ is the one to remember for
large messages. A mebibyte at 25 GB/s takes 42 µs, and a gradient is many
thousands of mebibytes. Software, NICs and switches add up to a fixed cost
that decides small messages. This is the line $\alpha + S / \beta$
that :numref:`sec_lm_server_paths` fitted to the links of a server, with the
latency $\alpha$ taken apart into its sources.

### Fat Trees
:label:`subsec_lm_hw_fat_tree`

How are thousands of NICs wired together? A switch has a fixed number of
ports, its *radix*, and one switch of radix $r$ joins $r$ endpoints. To join
more we need several switches, and we want two things from their
arrangement: a short path between any two endpoints, and enough parallel
paths that the upper part of the network is no narrower than the lower. Let
us build the smallest arrangement that has both.

Take two kinds of switch, all of radix $r$. *Leaf* switches hold the
endpoints, and *spine* switches join the leaves. A leaf divides its ports
into $r_\downarrow$ that face down to endpoints and $r_\uparrow$ that face
up, one to each spine. There are thus $r_\uparrow$ spines. Every spine
spends one port on each leaf, so there are $r$ leaves and $r\, r_\downarrow$
endpoints. If a leaf has as many ports up as down,
$r_\uparrow = r_\downarrow = r/2$, then every byte that enters it from below
can leave it above, and the network joins $r^2/2$ endpoints with
$r + r/2 = 3r/2$ switches. For $r = 64$ these are 2,048 endpoints on 96
switches. Two endpoints on the same leaf are one switch apart. Two on
different leaves are three switches apart and have $r/2$ paths to choose
from, one through each spine.

This is a *fat tree* :cite:`Leiserson.1985`: a tree whose branches grow
thicker toward the root, as those of a real tree do, so that the top is no
bottleneck. Built from identical
switches :cite:`Al-Fares.Loukissas.Vahdat.2008`, it gets its thick branches
from many thin uplinks in parallel. A third tier of switches repeats the
step and reaches $r^3/4$ endpoints with $5r^2/4$ switches, which is 65,536
and 5,120 at radix 64.

Uplinks are the expensive part, since each one occupies a port of a spine
and a long cable. A designer who wants more endpoints per switch gives a
leaf more ports down than up. The ratio $o = r_\downarrow / r_\uparrow$ is
the *oversubscription* of the leaf. The saving has a cost that is easy to
state. When all $r_\downarrow$ endpoints of one leaf send to other leaves at
once, they share $r_\uparrow$ uplinks, and each endpoint gets
$\beta\, r_\uparrow / r_\downarrow = \beta / o$ of its port's $\beta$.
Traffic between two endpoints of the same leaf never touches an uplink and
keeps the full rate. Oversubscription is therefore invisible to a job whose
nodes share a leaf, and it takes effect the moment a job spans two. It is
worth asking the scheduler where one's nodes are.

Oversubscription is the designed way of losing bandwidth between leaves.
There is an undesigned one as well, and one paragraph has to do here for a
topic that fills conferences. The traffic of a training job consists of few
flows, each of them large, and all of them start at the same moment, when a
step reaches its collective. A leaf that assigns each flow to one of its
uplinks by a hash balances well the thousands of small flows that Ethernet
networks were tuned for. With a handful of large ones, two may land on the
same uplink while the uplink beside it idles. The published accounts of
large training
clusters :cite:`Gangidi.Miao.Zheng.ea.2024,Qian.Xi.Cao.ea.2024,Jiang.Lin.Zhong.ea.2024,Grattafiori.Dubey.Jauhri.ea.2024`
are in good part about this: how to route few large flows over many paths,
and what to do when queues build up all the same. For our purposes their
subject shows up as a $\beta$ between leaves that falls below the rate of
the port, and varies from run to run, whenever a job shares uplinks with its
neighbors.

Training clusters add one idea to the construction, and it comes from the
node having eight NICs. The eight are not plugged into the same leaf. Nodes
are wired in *groups* that share a set of eight leaves, and NIC $i$ of every
node in a group goes to leaf $i$ of the group. All NICs with the same index,
together with their switches, form a *rail*. GPU 3 of one node then reaches
GPU 3 of every other node of its group through a single switch, and a
collective that pairs GPUs of equal index inside a group never touches an
uplink. Neither oversubscription nor a collision of flows can reach it.
Rails change none of the counts above: the endpoints are NICs, and the
number of nodes is the number of endpoints divided by eight.

One can go a step further and leave out the connections between different
rails altogether. A message from GPU 3 of one node to GPU 5 of another then
first moves to GPU 5 of its own node over NVLink and travels on rail 5 from
there. Such a *rail-only* network lets the scale-up domain do part of its
switching and saves a large part of the
switches :cite:`Wang.Ghobadi.Shakeri.ea.2023`. Here the two networks are
designed as one.

<!-- Figure slot: fig_lm_hw_two_networks: a rack of scale-up domains whose NICs join, rail by rail, the leaf switches of a leaf-spine network -->

<!-- Figure slot: fig_lm_hw_fat_tree: a two-tier fat tree without and with oversubscription, and a rail-only variant without links between rails -->

`fat_tree` builds such a network as a graph, with endpoints and switches as
vertices and cables as edges, and counts what it has built. Its branch for
three tiers is used in an exercise.

```{.python .input #networks-fat-tree-def}
%%tab pytorch
def fat_tree(radix, tiers, oversub=1.0, rails=1):  #@save
    """A two-tier (leaf-spine) or three-tier fat tree of radix-port
    switches whose edge switches have `down` endpoint ports and
    up = down / oversub uplinks; rails > 1 wires NIC i of each host to
    rail i's edge switch of its group. Counts and the graph (networkx)."""
    import networkx as nx
    r, G = radix, nx.Graph()
    up = int(r // (1 + oversub))
    down = int(round(oversub * up))
    if tiers == 2:  # every leaf has one link to each spine
        edge = [f'leaf{i}' for i in range(r)]
        G.add_edges_from((l, f'spine{j}') for l in edge for j in range(up))
    else:  # r pods: r/2 edge and `up` aggregation switches, r/2 cores each
        edge = [f'edge{p}.{i}' for p in range(r) for i in range(r // 2)]
        G.add_edges_from((e, f'agg{e[4:].split(".")[0]}.{j}')
                         for e in edge for j in range(up))
        G.add_edges_from((f'agg{p}.{j}', f'core{j}.{c}') for p in range(r)
                         for j in range(up) for c in range(r // 2))
    attach = {}  # endpoint -> its edge switch
    for g in range(len(edge) // rails):
        for h in range(down):
            for nic in range(rails):
                attach[f'host{g}.{h}/{nic}'] = edge[g * rails + nic]
    G.add_edges_from(attach.items())
    return dict(endpoints=len(attach), hosts=len(attach) // rails,
                switches=G.number_of_nodes() - len(attach),
                links=G.number_of_edges(), down=down, up=up, graph=G,
                edge_switches=edge, attach=attach)
```

The next cell checks the two counts and the bandwidth across leaves. The
check of the bandwidth does not use the formula. `cross_leaf_flow` computes
the maximum flow from the endpoints of one leaf to all the others when every
cable carries $\beta$ in each direction. We take $r = 64$, ports of 400 Gb/s
and eight rails, and expect 2,048 endpoints with a full $\beta$ each, and
half of $\beta$ at $o = 2$.

```{.python .input #networks-fat-tree}
%%tab pytorch
r, beta = 64, 400e9 / 8  # switch radix; one 400 Gb/s port, bytes/s per dir
for o in (1.0, 2.0):
    ft = fat_tree(radix=r, tiers=2, oversub=o, rails=8)
    flow = d2l.cross_leaf_flow(ft, beta) / (ft['down'] * beta)
    print(f"o = {o:g}: {ft['endpoints']:,} endpoints on {ft['hosts']} hosts, "
          f"{ft['switches']} switches, {ft['links']:,} links")
    print(f"  cross-leaf max-flow: {flow:.3f} beta per endpoint "
          f"(1 / o = {1 / o:.3f}, u/d = {ft['up']}/{ft['down']})")
    assert math.isclose(flow, ft['up'] / ft['down'])  # N1, exact
    if o == 1:
        assert (ft['endpoints'], ft['switches']) == (r**2 // 2, 3 * r // 2)
```

Without oversubscription the cell counts 2,048 endpoints, which are 256
nodes with eight NICs each, on 96 switches, and the maximum flow gives every
endpoint its full $\beta$ across leaves. At $o = 2$ a leaf has 42 ports down
and 21 up; the output prints $r_\uparrow / r_\downarrow$ as `u/d`. The
network then joins 2,688 endpoints with 85 switches, a third more endpoints
on eleven switches fewer, and each endpoint gets half of $\beta$ when its
whole leaf sends across. Both agreements are exact, and they had to be: the
cell checks our counting, not nature. The topology of a network can be
verified on paper. The latency of a message cannot.

### The Software Floor
:label:`subsec_lm_hw_software_floor`

A measurement of a scale-out link needs two nodes, and the box is one. What
a single machine can measure is the software through which a message passes
before it reaches a wire. This is worth doing for two reasons. The cost of
that software is a floor under the latency $\alpha$ that no cable and no
switch can lower. And it shows what RDMA is for. Nothing in this subsection
is a measurement of a data-center network.

We time three things, each on top of the one before. The first is the
operating system's path with no library on top: two Python processes pass a
message back and forth over a TCP socket on the loopback interface, which is
the kernel's network path with no card behind it. The second is gloo, the
collective library that PyTorch uses for tensors on CPUs, running an
all-reduce among two and among four processes, its *ranks*, over the same
loopback path. The third is NCCL on two cards of the box. Left alone, NCCL
uses shared memory there (:numref:`sec_lm_server_paths`). The four
environment variables in the call further below switch off its peer-to-peer,
shared-memory and InfiniBand transports and bind its sockets to the loopback
interface.

Every sweep runs over message sizes and is fitted as
in :numref:`sec_lm_server_paths`: the latency $\alpha$ from the messages of
up to 64 KiB, the bandwidth $\beta$ from those of 4 MiB and more. As
everywhere in this chapter, a cell shows a recorded run on the box and
repeats a few points on your machine as a live check, which tells you
whether your machine resembles ours (:numref:`subsec_lm_hw_measure`). The
brackets are 95% intervals over the three processes of the recorded run. For
a round trip through the kernel without a wire, tens of microseconds would
be a fair guess. What the libraries add is the open question.

```{.python .input #networks-gloo-floor}
%%tab pytorch
tcp = d2l.loopback_sweep(backend='tcp', ranks=(2,), max_bytes=2**24)
floor = d2l.loopback_sweep(backend='gloo', ranks=(2, 4), max_bytes=2**24)
```

The kernel's path, driven from Python, takes about 40 µs for a round trip,
20 µs for each direction. The gloo all-reduce takes 340 µs on two ranks and
1.1 ms on four. A ring all-reduce on $k$ ranks runs $2(k-1)$ steps one after
the other (:numref:`subsec_mg-ring`), two steps on two ranks and six on
four, so gloo spends 170 to 190 µs per step. Its latency grows with the
number of steps, and each step costs eight to nine times what the kernel
needs to pass a message one way. The larger part of gloo's latency is gloo.

One warning for readers who repeat this on their own machine. Our harness
pins every gloo rank to a physical core of its own. Left to the placement of
the operating system, the same sweep on the box gave about twice these
latencies. Pin first, then measure.

```{.python .input #networks-nccl-socket}
%%tab pytorch
sock = d2l.loopback_sweep(
    backend='nccl', ranks=(2,), max_bytes=2**28,
    env='NCCL_P2P_DISABLE=1 NCCL_SHM_DISABLE=1 NCCL_IB_DISABLE=1 '
        'NCCL_SOCKET_IFNAME=lo')
```

NCCL needs about 120 µs for an all-reduce over sockets on two cards, 60 µs
per step. Its $\beta$ of 1.6 GB/s is that of NCCL's default socket settings,
which we did not tune, since the subject here is $\alpha$.

Let us put the transports side by side. `transport_ladder` adds the box's
shared-memory path from :numref:`sec_lm_server_paths` and two quoted rows:
the round trip of an RDMA write on an InfiniBand port of 400 Gb/s, and one
hop over NVLink. The latencies of the first column are not all of one kind,
and the column `alpha of` says what each one is: a whole all-reduce, a round
trip, or a single hop. The column `per msg` puts them on one scale, the time
of one message in one direction, which is an all-reduce's $\alpha$ divided
by its ring steps, or half a round trip.

```{.python .input #networks-floor-compare}
%%tab pytorch
quoted = d2l.quoted_latencies()
ladder = d2l.transport_ladder(tcp, floor, sock, d2l.box_alpha_beta(),
                              quoted=quoted)
rdma = quoted.set_index('transport').alpha_us['RDMA, one NDR port']
assert (ladder[ladder.source == 'measured'].alpha_us > rdma).all()  # N2
```

The column `per msg` has three entries that we have not met. One NVLink hop
is quoted at 1.5 µs and one RDMA message at 2.5 µs, and NCCL's shared-memory
path on the box needs 5.5 µs per step, about 30 µs for an all-reduce on four
cards. The other rows are the ones that we have just read. Every transport
that we measured is slower than the quoted RDMA figure, although none of
them had a wire to cross.

The kernel's path costs about eight times as much as an RDMA message. This
is the case for RDMA in two rows of a table: its gain is the software that
it removes. A collective library, for its part, adds a cost per step of its
own, which can exceed that of the transport several times over. The latency
of a bare RDMA write, which is what a network test reports, is therefore not
the latency of a collective. The measured bandwidths, between 1.4 and 5.2
GB/s, are rates of copying within one machine and say nothing about a wire.
The quoted rows show what a wire carries. As for the latencies, a hundred
microseconds are nothing to a gradient of gigabytes and a great deal to the
activations of a single token.

## Placement of the Parallel Axes
:label:`subsec_lm_hw_layout`

We can now return to the question of the opening. A model is split over
chips along several *axes*, and a large job uses several at once. Data
parallelism copies the model to $k$ groups of chips, gives each a share of
the batch and sums the gradients once per step. Pipeline parallelism cuts
the stack of layers into $p$ stages on different chips. Tensor parallelism
splits every weight matrix over $t$ chips (:numref:`subsec_mg-splitting`).
Expert parallelism, for a mixture of experts (:numref:`sec_moe`), places the
experts on $e$ chips and sends every token to the chips that hold its
experts. The numbers $t$, $e$, $p$ and $k$ are the *degrees* of the axes.

Every axis exchanges bytes, and every axis could in principle use either
network. To decide, we compute one number for each axis and link,
the *communication-to-compute ratio* $\rho$: the time that a chip spends
sending, divided by the time that it spends on arithmetic. At $\rho = 0.1$,
a step in which nothing overlaps takes 10% longer than its arithmetic.

### Tensor Parallelism on a Link

We start with tensor parallelism. It is the easiest axis to count, and one
of the two that talk inside every layer.

Under tensor parallelism of degree $t$, each of $t$ chips holds a slice of
every weight matrix of a layer and computes its part of the layer's output
for every token. The parts must be added before the next layer can use them.
This takes one all-reduce after the attention block and one after the MLP in
the forward pass, and two more in the backward
pass :cite:`Shoeybi.Patwary.Puri.ea.2019`. The count has five steps.

1. *The message.* For one token, the output of a layer has $d$ elements,
   where $d$ is the width of the model, of $b_\textrm{el}$ bytes each.
1. *The bytes sent.* In a ring all-reduce every chip sends $2(t-1)/t$ times
   the message (:numref:`subsec_mg-ring`). Four all-reduces send
   $8\,\frac{t-1}{t}\, d\, b_\textrm{el}$ bytes per chip, token and layer.
1. *The time to send them.* A link that carries $\beta$ bytes per second in
   one direction needs these bytes divided by $\beta$.
1. *The arithmetic.* Training costs 6 FLOPs per token for every parameter of
   a weight matrix (:numref:`sec_scaling-laws`). A layer with
   $N_\textrm{layer}$ such parameters costs $6 N_\textrm{layer}$ FLOPs per
   token. Each chip does $1/t$ of them, at the rate $P_\textrm{eff}$ that it
   achieves in training.
1. *The ratio.* We divide the time of step 3 by the time of step 4:

$$
\rho_\textrm{tp} \;=\; \frac{8\,\frac{t-1}{t}\, d\, b_\textrm{el} \,/\, \beta}{6 N_\textrm{layer} \,/\, (t\, P_\textrm{eff})}
\;=\; \frac{4}{3}\,(t-1)\,\frac{d\, b_\textrm{el}}{N_\textrm{layer}}\, R_\textrm{link},
\qquad R_\textrm{link} = \frac{P_\textrm{eff}}{\beta}.
$$
:eqlabel:`eq_lm_hw_rho_tp`

The number of tokens has cancelled: no batch size makes tensor parallelism
cheaper. Three factors are left. The first, $t - 1$, grows with the degree,
because every added chip shrinks each chip's share of the arithmetic while
the bytes that it sends stay nearly the same. The second compares the bytes
of an activation with the parameters of a layer. Since $N_\textrm{layer}$
grows as $d^2$, this factor falls as $1/d$: a wide model is easier to split
than a narrow one. The third, $R_\textrm{link}$, is the ridge point
$P / \beta$ of :numref:`sec_perf_model`, there written $I^*$, with a link in
the place of the memory. It counts the FLOPs that the chip could have done
while the link moved one byte. :numref:`subsec_lm_hw_offload` computed it
for the link between a GPU and host memory, where it decided which state
may leave the card. Here it decides which chips may share a matrix.

Before we put in numbers, a word on $P_\textrm{eff}$. It is the rate that
the chip achieves over a training step and not the peak of its datasheet,
because a chip that computes more slowly leaves its links more time.
(:numref:`subsec_lm_hw_calibrate` used the same letter for the best single
product of a measured card. The average over a step is lower.) For a
cluster that we have not run we do not know it. We assume 0.4 of the dense
bf16 peak throughout. Such a fraction is a model FLOPs utilization (MFU),
and 0.4 is about what the report on Llama 3 gives for its largest
runs :cite:`Grattafiori.Dubey.Jauhri.ea.2024`. At the peak itself every
ratio of this section would be 2.5 times higher.

Now the smallest case. One layer of Qwen3-8B has $d = 4{,}096$ and
$N_\textrm{layer} = 193$ million parameters, 42 million in its attention
projections and 151 million in its MLP, and its activations are in bf16, so
$b_\textrm{el} = 2$. An A100 at 0.4 of its 312 TFLOP/s delivers just under
125 TFLOP/s, and NVLink carries 300 GB/s per direction, so
$R_\textrm{link} = 416$ FLOP per byte. For $t = 8$,

$$
\rho_\textrm{tp} \;=\; \frac{4}{3} \cdot 7 \cdot \frac{4{,}096 \cdot 2}{1.93 \cdot 10^{8}} \cdot 416 \;\approx\; 0.16.
$$

Eight A100s that share every matrix over NVLink spend a sixth as much time
sending as computing. The same eight chips in eight different nodes would
talk through NICs that are 12 times slower, and the ratio would be 2: two
seconds of waiting for every second of arithmetic.

One term is missing from this count: the latency $\alpha$ that we took such
trouble to measure on the box. In training it may be dropped. The
message of an all-reduce is the activation of every token that the chips
have in hand, and a single sequence of 4,096 tokens of this model already
makes 32 MiB. A port of 25 GB/s needs more than a millisecond to pass them
and NVLink a twelfth of that, against quoted latencies of a few microseconds
per message. In decoding it is the other way round. A step sends the
activations of a few tokens, some kilobytes. The term $S / \beta$ vanishes,
and the software floor is all that is left. That no batch size makes tensor
parallelism cheaper is thus a statement about bytes: once the latency
counts, a small batch makes it more expensive.

### The Other Three Axes

The other three ratios follow in the same way, and a sentence or two each
will do here; an exercise asks for the details.

Expert parallelism of degree $e$ sends each token to its experts and
collects the results, forward and backward. These are four all-to-all
exchanges per layer, in which every chip sends a different piece to every
other (:numref:`tab_collectives`). A token travels as $d\, b_\textrm{el}$
bytes to each of its $K$ experts, and a fraction $1 - 1/e$ of the experts
sit on another chip. The arithmetic to set against these bytes is that of
the experts. An expert of inner width $d_\textrm{ff}$ has
$3\, d\, d_\textrm{ff}$ parameters, and at six FLOPs for each parameter of
each of the $K$ experts a token costs $18\, K d\, d_\textrm{ff}$ FLOPs. The
count gives every chip the full rate of its link during an all-to-all, which
is true of a switch and not of a tree or a torus
(:numref:`sec_lm_server_paths`).

Pipeline parallelism sends a token's activation to the next stage in the
forward pass and a gradient of the same size to the previous stage in the
backward pass, $2 d\, b_\textrm{el}$ bytes against the $6 N_\textrm{stage}$
FLOPs of the parameters of one stage. Data parallelism sends the gradient of
all $N$ parameters around a ring once per step, $2\,\frac{k-1}{k}\, N b_g$
bytes at $b_g$ bytes per element, against $6 N n_\textrm{tok}$ FLOPs for the
$n_\textrm{tok}$ tokens that one replica processes in a step. Dividing as
before,

$$
\begin{aligned}
\rho_\textrm{ep} &= \frac{2\, b_\textrm{el}}{9\, d_\textrm{ff}} \left(1 - \frac{1}{e}\right) R_\textrm{link}, \\
\rho_\textrm{pp} &= \frac{d\, b_\textrm{el}}{3\, N_\textrm{stage}}\, R_\textrm{link}, \\
\rho_\textrm{dp} &= \frac{b_g}{3\, n_\textrm{tok}}\, \frac{k-1}{k}\, R_\textrm{link}.
\end{aligned}
$$
:eqlabel:`eq_lm_hw_rho_axes`

The formulas differ in what divides the bytes. Tensor and expert parallelism
exchange activations inside every layer, and the bytes of a token stand
against the arithmetic of one layer, or of one expert. Pipeline parallelism
exchanges the same activation once per stage, against all the layers of the
stage. Data parallelism speaks once per step, and its bytes stand against
every token of the step, so it is the only axis that a larger batch makes
cheaper. In the ratio of expert parallelism the width $d$ and the number $K$
of experts per token have cancelled. What remains is the inner width of an
expert: a narrow expert does little arithmetic for each byte that it
receives.

`layer_params` counts $N_\textrm{layer}$ from a configuration: the attention
projections and the MLP or, for a mixture of experts, the $K$ experts that a
token uses. `axis_ratio` holds the four formulas. In the code, `b` is
$b_\textrm{el}$ and `T` is $n_\textrm{tok}$.

```{.python .input #networks-axis-ratio-def}
%%tab pytorch
def layer_params(cfg):  #@save
    """Matmul parameters of one transformer layer that a token uses: the
    attention projections plus the MLP (K experts of width d_ff for a
    mixture of experts)."""
    d, d_h = cfg.hidden_size, cfg.head_dim
    attn = 2 * d * d_h * (cfg.num_attention_heads + cfg.num_key_value_heads)
    K = getattr(cfg, 'num_experts_per_tok', 0) or 1
    d_ff = (cfg.moe_intermediate_size if K > 1 else cfg.intermediate_size)
    return attn + K * 3 * d * d_ff

def axis_ratio(axis, cfg, link_ridge, b, t, e, n_stage, b_g, T, k):  #@save
    """D1: communication over compute time of one parallel axis ('tp',
    'ep', 'pp', 'dp') on a link of ridge R = P_eff / beta (FLOP per byte),
    with no overlap and attention FLOPs ignored; NaN for 'ep' of a dense
    model."""
    d, R, N_layer = cfg.hidden_size, link_ridge, layer_params(cfg)
    d_ff = getattr(cfg, 'moe_intermediate_size', None) or math.nan
    N_stage = cfg.num_hidden_layers * N_layer / n_stage
    rho = {'tp': lambda: 4 / 3 * (t - 1) * d * b / N_layer * R,
           'ep': lambda: 2 * b * (1 - 1 / e) / (9 * d_ff) * R,
           'pp': lambda: d * b / (3 * N_stage) * R,
           'dp': lambda: b_g / (3 * T) * R * (k - 1) / k}
    return rho[axis]()
```

We evaluate the ratios for a job that one can picture. Qwen3-8B trains on a
global batch of 1,024 sequences of 4,096 tokens, split over $k = 8$
replicas, with $p = 4$ pipeline stages and tensor parallelism of degree 8
or 2. The expert row belongs to Qwen3-30B-A3B, whose experts have an inner
width of 768, at $e = 8$. Activations and gradients are in bf16. The three
columns are three links: NVLink inside an A100 node, a NIC of that node, and
the path between the cards of the box. All three columns use the same chip,
an A100 at 125 TFLOP/s, so that they differ in the link alone.

```{.python .input #networks-axis-ratios}
%%tab pytorch
cfg_8b = d2l.hw_config('Qwen/Qwen3-8B')
cfg_moe = d2l.hw_config('Qwen/Qwen3-30B-A3B')
s, tokens_per_step, k = 4096, 1024 * 4096, 8  # sequence, tokens, replicas
par = dict(b=2, b_g=2, t=8, e=8, n_stage=4, T=tokens_per_step // k, k=k)
mfu = 0.4  # achieved share of the peak (an assumption)
P_eff = mfu * a100.p16_tflops * 1e12  # FLOP/s
ridges = {link: P_eff / beta for link, beta in
          d2l.link_betas(systems, d2l.box_alpha_beta()).items()}
cases = {'tp8 (8B)': ('tp', cfg_8b, {}), 'tp2 (8B)': ('tp', cfg_8b, {'t': 2}),
         'pp4 (8B)': ('pp', cfg_8b, {}), 'dp8 (8B)': ('dp', cfg_8b, {}),
         'ep8 (30B-A3B)': ('ep', cfg_moe, {})}
rho = pd.DataFrame({link: {row: axis_ratio(axis, cfg, R, **(par | deg))
                           for row, (axis, cfg, deg) in cases.items()}
                    for link, R in ridges.items()})
d2l.show_ratios(rho)
attn = d2l.flops_per_token(cfg_8b, T=s, causal_half=True) / \
    d2l.flops_per_token(cfg_8b) - 1
print(f'every column: one A100 at MFU {mfu:g}, {P_eff / 1e12:.0f} TFLOP/s')
print(f'ignored, both lower the ratios: attention adds {attn:.0%} to the '
      f'FLOPs at s = {s:,};')
print('overlap f multiplies a ratio by 1 - f')
assert (rho.loc['pp4 (8B)'] < rho.loc['tp8 (8B)']).all()  # D1's ordering
```

The top left entry is the 0.16 that we computed by hand. The first column as
a whole shows two classes of axis. Tensor parallelism of degree 8 and expert
parallelism stand near 0.2 even on NVLink. Pipeline and data parallelism
stay below a thousandth. The axes do not differ by a little, and that is
what makes it possible to place them at all.

Each step to the right multiplies a row by the ratio of two bandwidths.
Across the NIC, tensor parallelism of degree 8 stands at 2.0 and expert
parallelism at 2.5, and even the smallest degree of tensor parallelism, two
chips, costs 0.28. There is no cheap way to run tensor parallelism across
this NIC. Pipeline and data parallelism remain below one percent. On the
link of the box nothing is cheap. Tensor parallelism at 21 is out of the
question, and even pipeline and data parallelism would cost 8% and 6% behind
a chip as fast as an A100.

The last lines of the output name what the formulas ignore. Attention's own
arithmetic adds 7% to the FLOPs at this sequence length, and communication
that overlaps with arithmetic counts only for the part that does not. Both
corrections lower the ratios, so with respect to them the table errs on the
high side.

The expert row needs a comment. An expert of width 768 does so little
arithmetic per token that expert parallelism of degree 8 is chattier than
tensor parallelism of the same degree. By the formula, experts twice as wide
would halve its ratio, and so would activations that travel in a format of
one byte.

### The Layout Calculator

:numref:`sec_lm_server_paths` reached a rule from how often each collective
runs: tensor parallelism inside a node, data parallelism across nodes.
Practitioners have long followed it :cite:`Narayanan.Shoeybi.Casper.ea.2021`,
and the table has now put numbers on it. What the rule does not say is which
degree, and on which system. A domain may hold 8 chips, or 72, or 9,216, and
the chips behind the links differ in speed several times over. A calculator
turns the ratios into verdicts for whole systems.

A *layout* gives each axis a degree. The axes nest: $t$ chips share the
matrices, $e$ such groups share the experts, and $p$ such groups form a
pipeline. The $k$ replicas of data parallelism are counted differently. Each
of the $e$ groups that share the experts works on its own part of the batch.
It is a replica of everything but the experts, and it is counted among the
$k$. A job therefore holds $t\,p\,k$ chips, and the `ep8 pp4 dp256` that we
shall meet below describes 1,024 of them, not 8,192.

An axis runs on the scale-up link if all the chips that it spans fit in one
domain, and on the scale-out network otherwise. It *fits* if its ratio,
after overlap, is at most a threshold $\epsilon$, for which we take 0.15.

Overlap is the fraction $f$ of an axis's communication that proceeds while
the chip computes, and the ratio that counts is $\rho\,(1 - f)$. The
calculator assumes $f = 0$ for tensor parallelism, whose next matrix product
has to wait for the sum, 0.5 for expert parallelism, and 0.9 for pipeline
and data parallelism, whose messages can travel while other layers or other
batches are computed. These four values are assumptions in a dictionary, not
measurements, and they are the boldest assumptions of this section: two of
the verdicts below turn on them. A later chapter replaces them, and the
first-order ratios with them, by a cost model that is composed from measured
parts.

The calculator refines the data-parallel ratio in one place. The formula
cancelled $N$ on the understanding that the gradient which a chip sends is
as large as the parameters which its tokens use. That is not quite so. A
chip also holds the embeddings, and in a mixture of experts it holds every
expert while a token uses a few. The calculator therefore multiplies
$\rho_\textrm{dp}$ by the parameters that a chip holds, divided by the
parameters that a token uses. From the configurations this quotient is about
1.2 for Qwen3-8B and about 11 for Qwen3-30B-A3B, or about 1.9 when expert
parallelism of degree 8 spreads the experts over eight chips.

Besides the ratios, the calculator reports the memory that a layout needs
per chip: the 16 bytes of training state per parameter, divided among the
chips of the tensor, pipeline and expert axes. Activations are not counted.

```{.python .input #networks-layout-def}
%%tab pytorch
AXIS_OVERLAP = {'tp': 0.0, 'ep': 0.5, 'pp': 0.9, 'dp': 0.9}  #@save

def layout_fit(cfg, system, layout, tokens_per_step, p_eff=None, eps=0.15,
               overlap=AXIS_OVERLAP, b=2, b_g=2, mfu=1.0):  #@save
    """Per axis of a layout (degrees t, e, p, k) on a systems-table row:
    the link it lands on (scale-up when the ranks it spans fit in one
    domain), that link's ridge, GB per chip and step, the ratio after
    overlap and whether it fits; attrs: the training state per chip.
    P_eff is p_eff, else mfu times the chip's dense bf16 peak."""
    P = p_eff or mfu * system.p16_tflops * 1e12
    t, e, p, k = (layout[a] for a in 'tepk')
    degree = {'tp': t, 'ep': e, 'pp': p, 'dp': k}
    span = {'tp': t, 'ep': t * e, 'pp': t * e * p, 'dp': t * p * k}
    par = dict(b=b, b_g=b_g, t=t, e=e, n_stage=p, T=tokens_per_step / k, k=k)
    mem = d2l.state_per_chip(cfg, system, layout)
    t_c = (6 * cfg.num_hidden_layers * layer_params(cfg) * tokens_per_step
           / (t * p * k * P))  # compute seconds per chip and step
    t_axis = {'ep': t_c * d2l.expert_flop_share(cfg)}  # ep: expert FLOPs
    held = mem['n_held'] * t * p / (cfg.num_hidden_layers * layer_params(cfg))
    rows = {}
    for axis in (a for a in degree if degree[a] > 1):
        up = span[axis] <= system.domain_chips
        beta = 1e9 * (system.up_gbs_dir if up
                      else system.scaleout_gbs_per_chip)
        rho = axis_ratio(axis, cfg, P / beta, **par) * (
            held if axis == 'dp' else 1)
        rows[axis] = dict(degree=degree[axis], ridge=P / beta,
                          link='scale-up' if up else 'scale-out',
                          gb_per_step=rho * t_axis.get(axis, t_c) * beta / 1e9,
                          ratio=rho * (1 - overlap[axis]))
    fit = pd.DataFrame.from_dict(rows, orient='index')
    fit['fit'] = fit.ratio <= eps
    fit.attrs.update(mem, eps=eps)
    return fit
```

`layout_for` proposes the layout that we then test. Inside a domain it takes
tensor parallelism for the dense model and expert parallelism for the
mixture of experts, each at the largest power of two, up to 8, whose ratio
fits. It adds four pipeline stages and gives the rest of a job of 1,024
chips to data parallelism. A system without a scale-out network, which here
is the box, runs the job on the chips it has.

```{.python .input #networks-layout-for}
%%tab pytorch
def layout_for(cfg, system, degrees, job_chips, tokens_per_step, **kw):  #@save
    """The usual placement of a job of job_chips chips (all the system's
    chips when it has no scale-out network): the largest power-of-two t,
    then e, up to degrees and one domain, whose ratio fits (layout_fit
    with the keywords kw); p pipeline stages; data parallelism over the
    rest."""
    n = job_chips if system.has_scaleout else int(system.chips)
    D = int(min(system.domain_chips, n))

    def place(t, e):
        p = min(degrees['p'], n // (t * e))
        return dict(t=t, e=e, p=p, k=n // (t * p))

    def fits(axis, t, e):
        return layout_fit(cfg, system, place(t, e), tokens_per_step,
                          **kw).fit[axis]

    powers = lambda cap: [2**i for i in range(int(math.log2(cap)), 0, -1)]
    t = next((t for t in powers(min(degrees['t'], D)) if fits('tp', t, 1)), 1)
    e = next((e for e in powers(min(degrees['e'], D // t))
              if fits('ep', t, e)), 1)
    return place(t, e)
```

We ask for seven systems and the two models. The first line of the output
names the systems that the calculator leaves out, and why: neither Helios
nor the Trn3 UltraServer states a bf16 rate, and the second states no link
rates either. In the table, a cell lists the axes that land on the scale-up
link (`up`) or on the scale-out network (`out`) with their degrees, so `tp4`
is tensor parallelism over four chips, and an axis in parentheses exceeds
$\epsilon$. The columns headed `GB` give the training state per chip. Below
the table the cell draws a plot, to which we come once the table is read.

```{.python .input #networks-layout-fit}
%%tab pytorch
job_chips = 1024
degrees = {'8B': (cfg_8b, dict(t=8, e=1, p=4)),
           '30B-A3B': (cfg_moe, dict(t=1, e=8, p=4))}
chosen = d2l.stated_rates(systems.loc[[
    '8 x A100 SXM 40 GB', 'HGX B200', 'GB200 NVL72', 'Helios (72 x MI455X)',
    'Trn3 UltraServer', 'TPU v7 pod', 'this box (4 x RTX 4090)']])
fits = []
for _, system in chosen.iterrows():
    for cfg, deg in degrees.values():
        layout = layout_for(cfg, system, deg, job_chips, tokens_per_step,
                            mfu=mfu)
        fits.append(layout_fit(cfg, system, layout, tokens_per_step, mfu=mfu))
d2l.plot_layout_fit(fits)
d2l.show_layout_fit(fits)
```

Start with Qwen3-8B. On every system with switched scale-up links, tensor
parallelism lands inside the domain, at degree 4 on the A100 node and at
degree 2 on the two B200 systems, and data parallelism goes across the NICs,
over 64 or 128 replicas. Degree 8 on the A100 node is the 0.16 of our hand
count, which misses $\epsilon$ by a hair. Pipeline parallelism goes wherever
there is room. Two chips times four stages are eight chips, the whole of an
HGX B200 and a ninth of an NVL72, so on the B200 systems the pipeline stays
inside the domain. Four chips times four stages exceed the eight chips of
the A100 node, and its pipeline crosses the NICs, where it costs next to
nothing.

The degrees hold a surprise. The links of the B200 are three times as fast
as those of the A100, and yet the B200 is granted the smaller degree. The
reason is the ridge. The B200 is faster than the A100 by more than its links
are, so its link ridge is higher, about 1,000 FLOP per byte against 416, and
every ratio grows with the ridge. A faster chip makes its own links look
slower.

The NVL72 gets the same layout as the node of eight B200s. Its domain is
nine times as large, and no verdict for this model has changed, because the
degree of tensor parallelism is limited by the ridge of the link and not by
the size of the domain. What the larger domain provides is room for the
larger groups of a larger model, which an exercise explores.

The TPU pod holds the whole job in one domain, and nothing has to cross a
NIC. But the calculator grants it no tensor parallelism at all. One axis of
the torus carries 200 GB/s behind a fast chip, which makes a ridge more than
ten times that of the A100 node, and degree 2 comes to about a quarter where
0.15 was allowed.

This verdict says less about pods than about our conventions, and practice
shows it. PaLM was trained inside TPU pods with its weight matrices split
twelve ways :cite:`chowdhery2022palm`. Three things separate such a run from
our count. Qwen3-8B is a narrow model, and the factor $1/d$ penalizes it. A
group of chips that spans two axes of the torus has twice the links that our
table grants it. And the compiler for these machines cuts a collective and
the matrix product that depends on it into pieces, so that the traffic
travels while the product is under way :cite:`Wang.Wei.Sabne.ea.2022`, where
we assumed that none of it does. The ratio is a count and it stands. The
verdict rests on two conventions of ours, and on a torus both are too
cautious.

For the mixture of experts, expert parallelism takes the place of tensor
parallelism inside the domain: degree 8 on the A100 node, degree 2 on the
node of B200s, and none on the NVL72. The last two differ by very little.
The vendor rates the GPUs of the rack about a tenth above those of the node,
behind the same links, so the 0.14 of degree 2 on the node becomes 0.16 on
the rack, on the other side of $\epsilon$. This is the faster chip that
makes its links look slower once more, at the margin, and nobody should plan
a rack by it.

A rack of 72 GPUs on one fabric is built to spread experts widely. Whether
it can do so depends on the overlap, for which we assumed one half, and a
schedule can be built for more. The team behind DeepSeek-V3 spread its
experts over eight nodes, across the NICs :cite:`Liu.Feng.Xue.ea.2024`. Its
report puts the ratio of communication to computation there at about one,
the same order as the 2.5 that our table of ratios shows across a NIC, and
describes a schedule that was designed to hide all of this traffic behind
arithmetic. So the count is of the right order, and the overlap is whatever
a schedule achieves. We assumed a half and did not measure it.

The less expected result is in the parentheses. Data parallelism, the quiet
axis of the dense model, exceeds $\epsilon$ for the mixture of experts on
both B200 systems and on the TPU pod. One cause is that the gradient of a
mixture of experts covers all of its parameters, while the arithmetic of a
token covers the few experts that it uses, which is the factor of up to 11
above. The other is that 256 replicas leave each of them four sequences per
step. The remedy can be read off $\rho_\textrm{dp}$: more tokens per replica
and step, from a larger batch or from fewer replicas. Data parallelism is
the quiet axis only as long as each replica has enough to compute between
two exchanges.

The box is the last row. The calculator makes a pipeline of its four cards,
since tensor parallelism is out of the question on its link. The line below
the table says why this does not help: the 131 GB of training state of
Qwen3-8B come to 33 GB per card on four cards of 24 GB. A layout has to pass
two tests, and the ratios are only one of them.

In the plot the same verdicts appear as geometry. Every axis of every layout
is a point. Its horizontal position is the ridge of the link that it lands
on, and its height is the ratio after overlap. The color names the axis and
the marker the system. A filled marker lies on the scale-up link, an open
one on the scale-out network. The points of tensor and expert parallelism
lie within a factor of three below the dashed line, as they must wherever
`layout_for` tried the next degree and it failed. The points of the
pipelines lie far below it, and those of data parallelism climb with the
ridge until, for the mixture of experts, they cross the line. For a fixed
layout a ratio is proportional to the ridge of its link, so a faster chip
behind the same link moves each of its points to the right and upward by the
same factor.

### The Threshold

How much do these verdicts owe to the threshold? An $\epsilon$ of 0.15 says
that we accept a step up to 15% longer than its arithmetic, and nothing
forces that number on us. The next cell reads the axes of the same layouts
against a stricter and a looser threshold and lists every verdict that
changes.

```{.python .input #networks-epsilon}
%%tab pytorch
d2l.show_epsilon(fits, eps_values=(0.05, 0.3))
flips = [x for f in fits for x in f.ratio.dropna()
         if (x <= 0.05) != (x <= 0.3)]
assert flips  # N4: the boundary moves with epsilon
```

At $\epsilon = 0.05$ five verdicts change, and they are the five placements
of tensor and expert parallelism, whose ratios lie between 0.057 and 0.14.
At $\epsilon = 0.3$ one changes: data parallelism for the mixture of experts
on the TPU pod, at 0.21, now passes. No verdict on a pipeline moves, and
none on data parallelism for the dense model.

Look once more at the verdict that the looser threshold changed. Its 0.21 is
what an overlap of 0.9 leaves of a ratio of 2.1, and here the rule
$\rho\,(1 - f)$ overreaches. A chip that sends for two seconds and computes
for one does not finish its step in less than two, whatever the schedule. A
fixed overlap is a fair model of small ratios only. A ratio above one can
shed at most the one second of arithmetic that there is to hide behind.

The cell also has a blind spot. It re-reads the axes that the layouts
contain, and a degree that `layout_for` refused is in no layout. Three
refusals lay close to the line: tensor parallelism of degree 8 on the A100
node at 0.16, expert parallelism of degree 2 on the NVL72 at 0.16, and
tensor parallelism of degree 2 on the TPU pod at about a quarter. A
calculator with $\epsilon = 0.3$ would have granted all three.

So the calculator speaks with two degrees of confidence. It is firm at the
two ends. A pipeline passes everywhere, by more than an order of magnitude.
Tensor parallelism of degree 8 across a NIC stands at 2.0, and we have just
seen that no schedule hides a ratio of two. Between the ends, the degree of
tensor or expert parallelism inside a domain is a decision at the margin. It
moves with $\epsilon$, with the assumed overlap, with the assumed MFU of 0.4
and, as the NVL72 showed, with a tenth in a datasheet. The ratios are
counts, and we stand by them. How far to push an axis whose count lies near
the line is a question for a measurement.

### Training across Data Centers

One link is slower still than a NIC: the line between two buildings, or two
cities. Data parallelism survived the NIC because it speaks once per step.
Training across data centers, sometimes called *scale-across*, survives a
long-distance line by speaking less often than that. In DiLoCo each site
trains on its own for $H$ steps. Then the sites exchange how far their
parameters have moved, a pseudo-gradient, which an outer optimizer averages
and applies :cite:`Douillard.Feng.Rusu.ea.2023`. Streaming DiLoCo
synchronizes the parameters a part at a time and lets the exchange overlap
with the inner steps that follow :cite:`Douillard.Donchev.Rush.ea.2025`.
Whether the exchange stays hidden is a matter of counting: the line must
carry the $N b_g$ bytes of one synchronization within the time of $H$ steps.
The cell evaluates this for the 8.2 billion parameters of Qwen3-8B in bf16,
a synchronization every 100 steps, and steps of two seconds, which is our
assumption for such a run.

```{.python .input #networks-diloco}
%%tab pytorch
def diloco_wan_bandwidth(n_params, bytes_per_param, h_steps, t_step_s):  #@save
    """Bytes/s a WAN must carry to hide one synchronization of the
    parameters every h_steps steps of t_step_s seconds."""
    return n_params * bytes_per_param / (h_steps * t_step_s)

t_step_s = 2.0  # seconds per optimizer step of an 8B run (an assumption)
n_8b = d2l.ServingModel(cfg_8b, a100).n_params()[0]
wan = diloco_wan_bandwidth(n_8b, bytes_per_param=2, h_steps=100,
                           t_step_s=t_step_s)
print(f'WAN rate that hides a bf16 sync every 100 steps: '
      f'{wan * 8 / 1e9:.2f} Gb/s ({wan / 1e6:.0f} MB/s)')
```

The line has to carry 0.66 Gb/s, about a three-hundredth of one NIC port of
the A100 node. An exchange at every step would need a hundred times as much,
66 Gb/s, day and night, over a line between two cities. With a hundred steps
between two exchanges, bandwidth is not what stands in the way of training
across sites. Whether a model that takes a hundred solitary steps between
two exchanges learns as well as one trained in step is a question about
optimization, and the two papers are the place to look for the answer.

## RDMA between Two Nodes
:label:`subsec_lm_hw_two_nodes`

Two numbers of this section are still quotations: the bandwidth of one rail
and the latency of an RDMA write. To measure them takes two nodes, and the
box is one. The experiment is designed and waits for two nodes of eight A100
cards each, with one RDMA NIC per GPU. On each of the eight rails in turn,
the standard tools `ib_write_bw` and `ib_write_lat` time RDMA writes of 2
bytes to 8 MiB from one node to the other, and `fit_perftest` then fits
$\alpha$ and $\beta$ for each rail. Today the cell prints one status line
(C-T4 is the code of that planned run).
<!-- campaign: lm-hw-cluster-nccl-v1 -->

```{.python .input #networks-cluster-twin}
%%tab pytorch
d2l.show_fits(d2l.fit_perftest(d2l.hw_campaign_log('cluster-nccl')))
```

What do we expect of the run? Two things, and each of them can be refuted.
The bandwidth of a rail lies within 20% of the rate of its port, so at least
20 GB/s on a port of 200 Gb/s. A bandwidth well below that would send us
first to the configuration of the NICs and to the neighbors on the
switches, and we would repeat the run at another time of day before we
believed it. The latency of a small write, which `ib_write_lat` reports for
one direction, lies an order of magnitude below the 20 µs that one direction
of the kernel's path took on the box with no wire at all, near the quoted
2.5 µs. A latency of tens of microseconds would mean that the kernel is
still in the path. Until the log exists, the 25 GB/s and the 5 µs of a round
trip are quotations.

One question this test cannot answer, since it runs the rails one after
another: do eight rails at once deliver eight times what one rail does? The
same two nodes will answer it with an all-reduce on all rails and on one,
and that comparison belongs to the next section.
<!-- campaign: lm-hw-cluster-nccl-v1 -->

Even with both parameters measured, one assumption of this section would
remain. Every ratio took for granted that a collective moves its bytes
around a ring at the rate of the link, and that its latency does not matter.
The hardware promises neither. A library chooses an algorithm and a protocol
for every message, by the size of the message and by a table of what it
believes the links can do. Whether it chooses well is the subject
of :numref:`sec_lm_collectives`.

## Summary

A cluster has two networks: inside a scale-up domain a chip sends hundreds
of gigabytes per second to the other chips, and out of the domain it sends
through a network card, 6 to 18 times more slowly in the systems of our
table. A domain is described by its number of chips, its rate per chip and
direction, for which vendors' figures must be halved, and its memory. The
scale-out network is a fat tree of identical switches, which joins $r^2/2$
endpoints in two tiers and leaves each endpoint $\beta / o$ across leaves
under an oversubscription of $o$. Software sets a floor under its latency:
on one machine a message costs about 20 µs through the kernel and up to 190
µs through a collective library, against a quoted 2.5 µs for RDMA. Every
parallel axis has a communication-to-compute ratio that is proportional to
the ridge $P_\textrm{eff} / \beta$ of its link: tensor and expert
parallelism, near 0.2 on NVLink in our examples, belong inside a domain,
while pipeline and data parallelism, below a thousandth there, can cross the
NICs. The ratios are counts. The degree that fits inside a domain depends in
addition on an assumed threshold, overlap and utilization, and a faster chip
behind the same link is granted a smaller one.

## Exercises

1. **The other three ratios.**
    1. Derive $\rho_\textrm{ep}$, $\rho_\textrm{pp}$ and $\rho_\textrm{dp}$
       of :eqref:`eq_lm_hw_rho_axes` from the bytes and FLOPs that the text
       names. Where do $K$ and $d$ cancel in $\rho_\textrm{ep}$?
    1. Write $N_\textrm{layer} = c\, d^2$, compute $c$ for Qwen3-8B, and
       express $\rho_\textrm{tp}$ through $c$ and $d$. A model with the same
       $c$ is twice as wide. Which degree of tensor parallelism gives it the
       ratio that Qwen3-8B has at degree 8?
    1. Sharded training (:numref:`sec_sharding`) runs two all-gathers and
       one reduce-scatter over the parameters in every step, 1.5 times the
       bytes of data parallelism. Write its ratio. To which of the two
       classes of axis in the table does it belong, and does it stay there
       when a replica processes a single sequence of 4,096 tokens per step?
   :exlabel:`ex_lm_hw_net-ratios`

1. **Both directions.** `d2l.systems_table()` keeps the rate as quoted
   (`scaleup_gbs_per_chip`), a flag that says whether it adds both
   directions (`scaleup_dir`), and the page it came from (`source_url`).
    1. For three rows of your choice, open the page and decide whether the
       stated rate adds both directions. Do you agree with the flag?
    1. Recompute $\rho_\textrm{tp}$ of Qwen3-8B at $t = 8$ on NVLink with
       600 GB/s in place of 300 GB/s. Which degree would `layout_for` then
       choose on the A100 node, and how much training state per chip would
       the table print?
    1. On the torus row the loader takes the two links of one axis. Which
       rate would you use for an all-reduce among four chips in a line along
       one axis, and which for an all-to-all among the 64 chips of a cube?
       Give your reasoning; there is more than one defensible answer.
   :exlabel:`ex_lm_hw_net-directions`

1. **Fat trees of three tiers.**
    1. Derive the $r^3/4$ endpoints and $5r^2/4$ switches of a three-tier
       fat tree without oversubscription, and check both with
       `fat_tree(radix=8, tiers=3)`.
    1. A cluster has 384 nodes with eight NICs each. Why can two tiers of
       switches of radix 64 not join them without oversubscription? What is
       the smallest oversubscription at which two tiers suffice, and what
       bandwidth does it leave an endpoint across leaves?
    1. In a two-tier network of radix 64 with eight rails and no
       oversubscription, how many nodes share a group? Which pairs of GPUs
       in a group are one switch apart, and which path does a rail-only
       network give the other pairs?
   :exlabel:`ex_lm_hw_net-three-tiers`

1. **A job on two leaves.** A data-parallel job occupies every down port of
   two leaves with oversubscription $o$, and no other job uses their
   uplinks.
    1. The ring of its all-reduce visits all endpoints of one leaf and then
       all of the other. How many of its hops use an uplink? At which $o$
       does the job lose bandwidth?
    1. The ring alternates between the two leaves instead. What rate does
       each hop get, and at which $o$ has the job lost half of its
       bandwidth?
    1. The job runs an all-to-all in place of the ring. Which fraction of
       its traffic crosses the leaves, and at which $o$ has it lost half of
       its bandwidth?
    1. Which two questions would you ask a scheduler before you blame the
       network for a slow job?
   :exlabel:`ex_lm_hw_net-two-leaves`

1. [code] **One rack for a large mixture of experts.** Load the
   configuration of Qwen3-235B-A22B with
   `d2l.hw_config('Qwen/Qwen3-235B-A22B')`; no weights are needed.
    1. Compute its training state at 16 bytes per parameter. Does it fit the
       memory of one GB200 NVL72?
    1. Call `layout_fit` on the row `systems.loc['GB200 NVL72']` with
       `mfu=0.4` for every layout of powers of two with $t\, e\, p \le 72$
       and $k = 1$, at a number of tokens per step that you choose. List the
       layouts in which every axis fits, with their memory per chip.
    1. Which of the two tests fails first as the degrees shrink, the ratio
       or the memory of a chip (`hbm_gb_per_chip`)? How do your answers
       change at $\epsilon = 0.3$?
   :exlabel:`ex_lm_hw_net-nvl72`

1. **Overlap and its limit.** A chip computes for one second per step, and
   one of its axes sends for $\rho$ seconds.
    1. How long is the step under the best possible schedule? Which overlap
       $f$ in $\rho\,(1 - f)$ does this schedule correspond to, as a
       function of $\rho$?
    1. Which entries of the table of ratios can no schedule bring under
       $\epsilon = 0.15$?
    1. The report on DeepSeek-V3 gives a ratio of about one for its expert
       parallelism across nodes. What does the first part say about a
       schedule that hides all of it, and what happens to that schedule when
       the experts become half as wide?
   :exlabel:`ex_lm_hw_net-overlap`

1. **A line between two sites.** Steps take two seconds, as in the text.
    1. Two sites are joined by a line of 1 Gb/s. How often can they
       synchronize Qwen3-8B in bf16 without waiting for the line, and how
       often the 70-billion-parameter model of the opening?
    1. Streaming DiLoCo sends its pseudo-gradients in 4 bits per parameter.
       What does this change in the previous part? Which term of our count
       changes when the exchange overlaps with the inner steps that follow?
    1. The two sites are 3,000 km of fiber apart. What does the cable add
       to one exchange, at the 5 ns per meter of this section? For which of
       the four axes would the cable no longer be the term to forget?
   :exlabel:`ex_lm_hw_net-wan`

1. [code] **The software floor of your machine.** Write a ping-pong between
   two processes over a TCP socket on the loopback interface, with
   `TCP_NODELAY` set, for message sizes from 64 bytes to 16 MiB.
    1. Fit $\alpha$ from the messages of up to 64 KiB and $\beta$ from those
       of 4 MiB and more, and compare both with the first row of the
       transport table.
    1. Repeat the measurement with both processes pinned to one logical CPU,
       to the two logical CPUs of one physical core, and to two physical
       cores. Which of the two parameters moves, and why?
    1. Send every message as two writes, a header of 4 bytes and then the
       payload, once with and once without `TCP_NODELAY`. Explain what you
       see for small messages.
   :exlabel:`ex_lm_hw_net-floor`

1. **A system with a missing rate.** Helios states a scale-up rate, 1,810
   GB/s per chip and direction in our table, and no bf16 rate.
    1. For Qwen3-8B with no overlap and $\epsilon = 0.15$, compute the
       largest $P_\textrm{eff}$ at which tensor parallelism of degree 8, 4
       and 2 fits on these links.
    1. The HGX B200 was granted degree 2 at a link ridge of about 1,000 FLOP
       per byte. At which $P_\textrm{eff}$ would Helios have this ridge?
    1. The row of UALink 1.0 has 1,024 chips per domain and no rates. Choose
       a rate per chip and direction and a chip, add the row to a copy of
       the table, and run the calculator on it. Which of your two choices
       decides the verdicts?
   :exlabel:`ex_lm_hw_net-missing-rate`

1. **All rails against one rail.** A node has eight NICs of 25 GB/s. A
   bandwidth test between two such nodes reaches 23 GB/s on one rail.
    1. Name three resources that eight rails running at once share and that
       one rail has to itself, inside the node and outside it.
    1. For each of them, describe a measurement that would show whether it
       limits the eight rails.
    1. [needs two nodes with RDMA] Run `ib_write_bw --report_gbits` on one
       rail and on all rails at once, at 64 KiB and at 8 MiB, read the logs
       with `d2l.parse_perftest`, and attribute the difference.
   :exlabel:`ex_lm_hw_net-rails`

<!-- slides -->

::: {.slide}
::: {.cover}
[Dive into Deep Learning · §22.6]{.kicker}

Scale-Up Domains and Scale-Out Networks<br>**two networks · three numbers per domain · fat trees · the software floor · communication-to-compute ratios · layouts**
:::
:::

::: {.slide title="A 70B Training State Leaves the Node"}
[The question]{.kicker}

A dense model of 70 billion parameters holds 16 bytes per parameter in
mixed-precision training. Where does that state live?

@!networks-opening

::: {.d2l-note}
Four nodes of eight A100 40 GB are needed before any activation is stored,
and the way out of a node is 12 times slower than the way across it. Which
traffic may take the slow way?
:::
:::

::: {.slide title="Two Networks and the Border between Them"}
[The idea]{.kicker}

Each way of splitting a model exchanges a countable number of bytes per FLOP.
That number says on which side of the border the split can live.

| | scale-up domain | scale-out network |
|---|---|---|
| joins | the chips of one node, rack or pod | the domains |
| built from | dedicated links and switches, or a torus | one NIC per GPU, cables, a fat tree of switches |
| rate per chip and direction | hundreds of GB/s | tens of GB/s |
| grows by | a larger machine | more machines |
| A100 node | NVLink, 300 GB/s | InfiniBand, 25 GB/s |
:::

::: {.slide title="Three Numbers Describe a Domain"}
[Scale-up domains]{.kicker}

- **Chips per domain:** how many chips of a split can sit on fast links.
  Eight on a board, 72 or 144 in a rack, thousands in a torus.
- **Rate per chip and direction:** the $\beta$ of every formula that follows.
- **Memory of the domain:** which models fit without leaving it. The 1.13 TB
  that took four A100 nodes is less than a tenth of one GB200 NVL72.

::: {.d2l-note .warn}
Vendors add both directions. The A100's 600 GB/s of NVLink is 300 GB/s out
and 300 GB/s in, and a chip that sends uses one direction. Quoted sums are
halved here.
:::
:::

::: {.slide title="Systems per Chip and Direction" layout="tall-output"}
[Quoted rows; the last one measured]{.kicker}

Blank cells are numbers that the source does not state. A torus row counts
the two links of one axis.

@!networks-systems

::: {.d2l-note}
From the A100 to the B200 node the rate tripled and the domain stayed at
eight chips. Racks extend it to 72 and 144 chips, a TPU pod to thousands,
over links that only neighbors share.
:::
:::

::: {.slide title="Scale-Out: One NIC per GPU, and RDMA"}
[Scale-out networks]{.kicker}

- **One NIC per GPU:** 200 Gb/s (25 GB/s) on the A100 node, 400 Gb/s on H100
  and B200 nodes. A chip sends 6 to 18 times faster into its domain than out
  of it.
- **RDMA:** the sender's card writes into the memory of the receiving
  process, and the kernel of neither machine handles the bytes. Its gain is
  the software that it removes.
- **InfiniBand:** a sender transmits only against announced buffer space, so
  no packet is dropped for lack of room. HDR is its generation of 200 Gb/s,
  NDR the one of 400 Gb/s.
- **RoCE:** the same transport over Ethernet, which drops packets when a
  buffer overflows and must be configured so that it does not.
:::

::: {.slide title="The Cost of One Message between Nodes"}
[Latency budget]{.kicker}

Follow $S$ bytes from a GPU in one node to a GPU in another. The line
$\alpha + S / \beta$ of a link, with $\alpha$ taken apart:

| term | size | decides |
|---|---|---|
| software and NIC at both ends | fixed | small messages |
| switches on the path | fixed per hop | small messages |
| cable | 5 ns per meter: 150 ns for 30 m | nothing |
| the bytes, $S / \beta$ | 42 µs per MiB at 25 GB/s | gradients |
:::

::: {.slide title="A Fat Tree from Identical Switches"}
[Topology]{.kicker}

- A leaf of radix $r$ holds endpoints on $r_\downarrow$ ports and reaches
  every spine with one of its $r_\uparrow$ uplinks.
- There are $r_\uparrow$ spines, and the $r$ ports of a spine allow $r$
  leaves: $r\, r_\downarrow$ endpoints.
- With $r_\uparrow = r_\downarrow = r/2$ no leaf is a bottleneck:
  $r^2/2$ endpoints on $3r/2$ switches. Radix 64 gives 2,048 endpoints on 96
  switches, any two at most three switches apart.
- A third tier reaches $r^3/4$ endpoints on $5r^2/4$ switches.

::: {.d2l-note .rule}
Oversubscription $o = r_\downarrow / r_\uparrow$ puts more endpoints on a
switch. When a whole leaf sends to other leaves, each endpoint gets
$\beta / o$. Traffic inside a leaf keeps $\beta$.
:::
:::

::: {.slide title="Rails: NIC i of Every Node on Leaf i"}
[Training clusters]{.kicker}

A node has eight NICs, and they do not share a leaf. A *group* of nodes
shares eight leaves, one per *rail*:

| | leaf 0 | leaf 1 | ... | leaf 7 |
|---|---|---|---|---|
| node A | NIC 0 | NIC 1 | ... | NIC 7 |
| node B | NIC 0 | NIC 1 | ... | NIC 7 |

- GPU 3 of every node in the group is one switch from GPU 3 of every other.
  A collective that pairs equal indices uses no uplink.
- Uplinks are where bandwidth is lost: by oversubscription, and when a hash
  puts two large flows on the same uplink.
- **Rail-only:** no links between rails. GPU 3 reaches GPU 5 of another node
  through its own GPU 5: NVLink first, then rail 5.
:::

::: {.slide title="Counts and Cross-Leaf Bandwidth, Checked"}
[By construction]{.kicker}

The network is built as a graph, switch by switch. The bandwidth across
leaves is a maximum flow over that graph, not the formula.

@!networks-fat-tree

::: {.d2l-note}
At $o = 2$: a third more endpoints on eleven fewer switches, and half the
bandwidth across leaves. A job inside one leaf never notices, so ask the
scheduler where the nodes are.
:::
:::

::: {.slide title="What One Machine Can Measure of a Network"}
[The software floor]{.kicker}

- **No wire:** the box is one node. It can time the software that a message
  passes before it reaches a wire, a cost that no cable or switch lowers.
- **The kernel:** a TCP ping-pong between two Python processes on the
  loopback interface.
- **gloo:** PyTorch's collective library for CPU tensors; an all-reduce on 2
  and 4 ranks over loopback TCP.
- **NCCL over sockets:** its shared-memory, peer-to-peer and InfiniBand
  transports switched off.

::: {.d2l-note .warn}
None of this is a data-center network. Pin every rank to a physical core of
its own before measuring: unpinned, gloo's latency on the box was about
twice as high.
:::
:::

::: {.slide title="A Ladder of Transports"}
[Measured on the box; two rows quoted]{.kicker}

The column `per msg` puts every latency on one scale, one message in one
direction: an all-reduce's $\alpha$ over its ring steps, or half a round trip.

@!networks-floor-compare

::: {.d2l-note}
Per message: RDMA 2.5 µs (quoted), the kernel about 20 µs, a step of gloo 170
to 190 µs. RDMA's gain is the software that it removes, and a collective
library can cost more per step than its transport.
:::
:::

::: {.slide title="Communication over Compute: Tensor Parallelism"}
[The derivation]{.kicker}

$\rho$ is the time a chip spends sending over the time it spends on
arithmetic. At $\rho = 0.1$ a step with no overlap takes 10% longer.

- **Message:** $d\, b_\textrm{el}$ bytes per token, one layer output of
  width $d$.
- **Bytes sent:** four ring all-reduces per layer, each $2(t-1)/t$ messages
  per chip.
- **Arithmetic:** $6 N_\textrm{layer}$ FLOPs per token and layer, $1/t$ of
  them per chip, at the achieved rate $P_\textrm{eff}$.

$$\rho_\textrm{tp} = \frac{4}{3}\,(t-1)\,\frac{d\, b_\textrm{el}}{N_\textrm{layer}}\, R_\textrm{link}, \qquad R_\textrm{link} = \frac{P_\textrm{eff}}{\beta}$$

::: {.d2l-note .rule}
The tokens cancel: no batch size makes tensor parallelism cheaper.
$R_\textrm{link}$ is a ridge point with a link in the place of the memory:
the FLOPs a chip could do while the link moves one byte.
:::
:::

::: {.slide title="The Smallest Case: Qwen3-8B on Eight A100s"}
[Numbers]{.kicker}

Over NVLink the chips send for a sixth of the time they compute. Across the
NICs they would wait two seconds for every second of arithmetic.

| quantity | value |
|---|---|
| width $d$ and bytes per element | 4,096 and 2 (bf16) |
| matrix parameters of one layer, $N_\textrm{layer}$ | 193 million |
| achieved rate $P_\textrm{eff}$ | 0.4 of the peak of 312 TFLOP/s (an assumed MFU) |
| NVLink per direction | 300 GB/s, so $R_\textrm{link} = 416$ FLOP/byte |
| $\rho_\textrm{tp}$ at $t = 8$ on NVLink | 0.16 |
| the same across NICs, 12 times slower | 2.0 |

::: {.d2l-note}
The count drops the latency. In training a message is megabytes (one
sequence: 32 MiB), and the bytes decide. In decoding it is kilobytes, and
the software floor decides.
:::
:::

::: {.slide title="Four Axes, Four Ratios"}
[What divides the bytes]{.kicker}

Only data parallelism gets cheaper with a larger batch. Every ratio is this
factor times $R_\textrm{link}$:

| axis | exchanges | against | factor |
|---|---|---|---|
| tensor, degree $t$ | 4 all-reduces of activations per layer | one layer's FLOPs | $\frac{4}{3}(t-1)\, d\, b_\textrm{el} / N_\textrm{layer}$ |
| expert, degree $e$ | 4 all-to-alls of activations per layer | the experts' FLOPs | $2 b_\textrm{el} (1 - 1/e) / (9 d_\textrm{ff})$ |
| pipeline, $p$ stages | an activation forward, a gradient back | one stage's FLOPs | $d\, b_\textrm{el} / (3 N_\textrm{stage})$ |
| data, $k$ replicas | the gradient, once per step | all tokens of a step | $b_g (k-1) / (3 k\, n_\textrm{tok})$ |
:::

::: {.slide title="Ratios on Three Links"}
[Qwen3-8B and Qwen3-30B-A3B behind one A100]{.kicker}

@!networks-axis-ratios

::: {.d2l-note}
Two classes of axis: near 0.2 on NVLink (tensor at degree 8, expert) and
below a thousandth (pipeline, data). Across the NIC even two-way tensor
parallelism costs 0.28.
:::
:::

::: {.slide title="The Layout Calculator"}
[Rules and assumptions]{.kicker}

- **Layout:** degrees $(t, e, p, k)$: tensor groups inside expert groups
  inside pipelines. Expert groups count among the $k$ replicas, so a job
  holds $t\,p\,k$ chips.
- **Landing:** an axis uses the scale-up link if the chips it spans fit in
  one domain, and the scale-out network otherwise.
- **Fit:** $\rho\,(1 - f) \le \epsilon = 0.15$, with an overlap $f$ of 0 for
  tensor, 0.5 for expert, 0.9 for pipeline and data parallelism.
- **Placement:** the largest power-of-two tensor or expert degree that fits,
  four stages, data parallelism over the rest of 1,024 chips.
- **Memory:** 16 bytes of training state per parameter, divided over the
  tensor, pipeline and expert axes.

::: {.d2l-note .warn}
The threshold, the overlaps and the MFU of 0.4 (the achieved share of the
peak rate) are assumptions, not measurements.
:::
:::

::: {.slide title="Verdicts on Five Systems"}
[Computed]{.kicker}

A cell lists the axes on the scale-up link (`up`) and on the scale-out
network (`out`) with their degrees. `GB` is the training state per chip.

@!networks-layout-fit[out=1]

::: {.d2l-note}
Tensor parallelism lands inside the domain at the degree that fits: 4 on the
A100 node, 2 behind the faster B200. In parentheses, over $\epsilon$: data
parallelism for the mixture of experts at four sequences per replica.
`ep8 pp4 dp256` is 1,024 chips: expert groups count among the replicas.
:::
:::

::: {.slide title="A Faster Chip Makes Its Links Look Slower"}
[Every axis at the ridge of its link]{.kicker}

::: {.cols .vc}
::: {.col}
- Each point is one axis of one layout: the ridge of its link across, its
  ratio after overlap upward.
- Tensor and expert points lie within a factor of three below $\epsilon$
  wherever the next degree was tried and failed. Pipelines lie far below.
- For a fixed layout a ratio is proportional to the ridge, so a faster chip
  moves its points right and up.
:::

::: {.col .fig}
@!networks-layout-fit[out=2]
:::
:::
:::

::: {.slide title="The Threshold Is a Choice"}
[Sensitivity]{.kicker}

The same layouts, read against a stricter and a looser threshold:

@!networks-epsilon

::: {.d2l-note}
All five tensor and expert placements fall at $\epsilon = 0.05$, and no
pipeline verdict moves. The change at 0.3 is the overlap rule overreaching:
0.21 is a tenth of a ratio of 2.1. The cell cannot loosen a refusal. Three
were close and would pass at 0.3: tensor degree 8 on the A100 node (0.16),
expert degree 2 on the NVL72 (0.16), tensor degree 2 on the TPU pod (about
0.25).
:::
:::

::: {.slide title="Two Verdicts That Practice Contradicts"}
[Where the assumptions fail]{.kicker}

The ratios are counts and stand. A verdict is only as good as the overlap
and the link rate that were assumed for it.

| verdict | practice | assumption at fault |
|---|---|---|
| no tensor parallelism on a TPU pod | PaLM: weight matrices split 12 ways inside a pod | one torus axis of links; overlap 0, while the compiler overlaps a collective with its matrix product |
| no expert parallelism on the NVL72 | DeepSeek-V3: experts over 8 nodes at a ratio near 1, hidden by its schedule | overlap 0.5; the verdict flips on a tenth in the rated speed |

::: {.d2l-note .rule}
Only a ratio well above one is beyond rescue: a chip that sends for two
seconds and computes for one does not finish its step in less than two.
:::
:::

::: {.slide title="Training across Data Centers"}
[Scale-across]{.kicker}

- **DiLoCo:** each site takes $H$ steps alone, then the sites exchange how
  far their parameters moved, and an outer optimizer applies the average.
- **Streaming DiLoCo:** parts of the parameters in turn, overlapping with
  the inner steps that follow.
- **Hidden if** the line carries $N b_g$ bytes within the time of $H$ steps.

@!networks-diloco

::: {.d2l-note}
About a three-hundredth of one 200 Gb/s port, for steps of two seconds
(assumed); an exchange at every step would need 66 Gb/s. Bandwidth is not
the obstacle. Whether 100 solitary steps train as well is a question of
optimization.
:::
:::

::: {.slide title="Pending: RDMA between Two A100 Nodes"}
[A prediction to check]{.kicker}

Not run yet. Two nodes of eight A100s with one RDMA NIC per GPU settle both
rows: RDMA writes of 2 bytes to 8 MiB on each rail in turn. Until then the
25 GB/s and the 5 µs of a round trip are quotations.

| quantity | prediction | what would contradict it |
|---|---|---|
| bandwidth of one rail | within 20% of the port: at least 20 GB/s | far less, after NIC configuration and neighbors are ruled out |
| latency of a small RDMA write, one way | an order of magnitude below the kernel's 20 µs, near 2.5 µs | tens of microseconds: the kernel is still in the path |

::: {.d2l-note}
Whether eight rails at once deliver eight times one rail, this test cannot
say. The same nodes answer it with an all-reduce on all rails and on one.
:::
:::

::: {.slide title="Check: Ridges, Trees and Lines"}
[Check]{.kicker}

1. A chip achieves 500 TFLOP/s behind links of 250 GB/s per direction. What
   is the ridge of the link, and what is $\rho_\textrm{tp}$ of Qwen3-8B at
   $t = 2$?
2. Switches have 32 ports. How many endpoints does a two-tier fat tree join
   without oversubscription, and on how many switches?
3. A line carries 1 Gb/s. How often can two sites exchange a bf16 copy of a
   model with 10 billion parameters without waiting for the line?

::: {.fragment .fade-up}
::: {.d2l-note}
**Answers.** (1) 2,000 FLOP/byte;
$\frac{4}{3} \cdot 1 \cdot \frac{8{,}192}{1.93 \cdot 10^{8}} \cdot 2{,}000 \approx 0.11$.
(2) $32^2 / 2 = 512$ endpoints on $48$ switches.
(3) 20 GB are 160 Gb: every 160 s.
:::
:::
:::

::: {.slide title="Summary: Two Networks and Four Axes"}
[Takeaways]{.kicker}

| question | answer | in numbers |
|---|---|---|
| What describes a domain? | chips, rate per chip and direction, memory | A100 node: 8 chips, 300 GB/s, 0.32 TB |
| How much slower is the way out? | one NIC per GPU | 6 to 18 times; 12 on the A100 node |
| How large is a fat tree? | $r^2/2$ endpoints in two tiers, $\beta / o$ across leaves | 2,048 endpoints at radix 64 |
| What does software cost? | a floor under the latency | per message: kernel 20 µs, gloo up to 190 µs, RDMA 2.5 µs (quoted) |
| Which axes stay inside a domain? | tensor and expert parallelism | 0.16 and 0.21 on NVLink; 2.0 and 2.5 across a NIC |
| Which axes may cross? | pipeline and data parallelism | below 0.001 on NVLink, below 0.01 across a NIC |
| What moves the boundary? | threshold, overlap, MFU and the speed of the chip | degree 4 on the A100 node, 2 behind a B200 |
:::
