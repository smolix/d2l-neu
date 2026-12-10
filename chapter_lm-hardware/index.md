# Hardware for Training and Inference
:label:`chap_lm_hardware`

<!-- For maintainers. Plan: docs/llm/language_models_part_plan.md, "Chapter 5
Hardware for Training and Inference"; blueprint
docs/llm/blueprints/ch05_hardware.md. The plan's Further Reading entry for
this chapter is "none", so the chapter has no further-reading notebook.
Assignment A6a of the plan is deferred and is not referenced. -->

We have trained a language model on four GPUs and put a price on the tokens
that it will generate (:numref:`chap_lm_pretraining`). Both numbers belonged
to one machine: the reference model trained on the four consumer cards of
our own server, and :numref:`sec_lm_budgets` timed a generated token on one
of them. Suppose that a colleague offers us a week on a server with eight
data-center GPUs. Would the run finish sooner? Would a token cost less?
Would a model ten times the size run there at all? Nothing that we have
measured answers such questions. We timed a card, and we did not ask why it
gave the numbers that it gave.

The answers come from an idea that we have used once already.
:numref:`sec_perf_model` described a GPU by its ridge point, the arithmetic
that the chip can do in the time it reads one byte from its memory. An
operation that does less with each byte waits for bytes, and faster
arithmetic does not help it. The argument holds whatever the bytes
cross. They also travel from the host to a card, from one card to the next
and from one server to another, each time over a link with a rate of its
own, and each time we can ask how much arithmetic the work does for every
byte that has to cross. Short messages add one term, a fixed delay before
the first byte arrives. One ratio and one delay are a crude account of such
machines. They turn out to be enough to read a datasheet, to lay out a model
on a cluster and to price a token, and we report the steps at which they
fail.

The chapter works outward from the chip.
:numref:`sec_lm_accelerator_design` reads a datasheet as the record of how a
designer spent die area, power and package edge, and
:numref:`sec_lm_kernels` writes an attention kernel to see what software
must do before a chip delivers what its datasheet states. Then comes the
work. Training, reading a prompt and writing tokens are each limited by a
different number of the same chip (:numref:`sec_lm_workload_hardware`), and
of the bytes that do not fit a GPU, some can live in host memory or on a
drive without stalling it (:numref:`sec_lm_memory_tiers`). Three sections
follow the bytes that leave a chip: over the links inside a server, over the
two networks of a cluster, and through the library that decides how GPUs
exchange a message (:numref:`sec_lm_server_paths` to
:numref:`sec_lm_collectives`). All of these sections end in a time, and
:numref:`sec_lm_energy_cost` converts the times into joules and dollars.

The roofline, number formats, compilation and the ring all-reduce belong to
:numref:`chap_performance`, which we assume together with the key–value
cache (:numref:`sec_kv-cache`); we restate what we need in a sentence and do
not teach it again. The algorithms that divide a model among chips, and what
becomes of utilization and of failures on a large cluster, are the subject
of :numref:`chap_lm_parallelism`. Kernels for decoding and serving systems
follow in :numref:`chap_lm_inference` and :numref:`chap_lm_serving`, and for
buying and renting we point to the Tools appendix
(:numref:`sec_hardware_buyers`, :numref:`sec_cloud_instances`).

A chapter on hardware has an awkward property: its subject does not fit into
a notebook. We measure the machine that we own, a server with four RTX 4090
cards of 24 GB each, and say of every number which of four kinds it is:
*measured* on that server, *quoted* from a datasheet or a publication,
*computed* from the configuration of a model, or *pending*. The experiments
were also designed for one A100 card, for a server with eight of them joined
by NVLink, and for two such servers on an RDMA network, and those runs have
not been made yet. Where one is missing, the text states a prediction, the
result that would refute it and the machine that will settle it. No number
of a consumer card stands in for a data-center chip.

The tables and plots are recorded runs on our server. Each cell repeats a
few of its points on your GPU and prints the result. One GPU with 24 GB
serves for most pages. The pages on servers, networks and collectives use
two or four cards and show the recorded run alone where they are missing, as
every page does without a GPU. Models enter as configurations with random
weights, so hardly any weights are downloaded. No notebook calls a paid
service.

```toc
:maxdepth: 2

accelerator-design
kernels
workload-hardware
memory-tiers
server-paths
networks
collectives
energy-cost
```

## Resources and Further Reading {.unnumbered}

The resources below accompany the sections of this chapter, and each names
the section it goes with. If you read only three, read the chapters on GPUs
and on inference of *How to Scale Your Model*, the fused-attention tutorial
of Triton and *The Datacenter as a Computer*. Between them they cover the
arithmetic of a chip and its links, the writing of a tiled kernel, and what
a building full of such chips costs to run. The chapter has no notebook of
further reading.

**Courses**

- [Stanford CS336: Language Modeling from Scratch](https://cs336.stanford.edu/) gives its [second assignment](https://github.com/stanford-cs336/assignment2-systems) to systems: students profile a model and write FlashAttention-2 in Triton. It is the closest companion to :numref:`sec_lm_kernels`.
- [CMU 11-868: Large Language Model Systems](https://llmsystem.github.io/llmsystem2026spring/) teaches GPU programming and GPU acceleration before distributed training, which is the order of this chapter and the next.
- The syllabus of [Scalable AI at Berkeley](https://scalable-ai.eecs.berkeley.edu/assets/syllabus.pdf) covers hardware constraints and interconnect topology, and gives each group of students one server with eight GPUs, the kind of machine whose graph :numref:`sec_lm_server_paths` draws.

**Chips, kernels and workloads**

- [How to Scale Your Model](https://jax-ml.github.io/scaling-book/) derives the performance of a transformer from the numbers of its chips. Read [How to Think About GPUs](https://jax-ml.github.io/scaling-book/gpus/) with :numref:`sec_lm_accelerator_design` and :numref:`sec_lm_networks`, [All About Transformer Inference](https://jax-ml.github.io/scaling-book/inference/) with the decode step of :numref:`sec_lm_workload_hardware`, and the chapter on [sharding](https://jax-ml.github.io/scaling-book/sharding/) with the collectives of :numref:`sec_lm_server_paths` and :numref:`sec_lm_collectives`.
- The [Modal GPU Glossary](https://modal.com/gpu-glossary) defines the vocabulary of :numref:`sec_lm_accelerator_design` and :numref:`sec_lm_kernels`, from streaming multiprocessors and warps to tensor cores, with every entry linked to its neighbors.
- The [GPU MODE lectures](https://github.com/gpu-mode/lectures) are talks by practitioners on profiling, microbenchmarks and Triton, a second voice on the methods of :numref:`sec_lm_kernels`.
- The [Triton tutorials](https://triton-lang.org/main/getting-started/tutorials/index.html) begin about where our RMSNorm kernel begins, and the one on [fused attention](https://triton-lang.org/main/getting-started/tutorials/06-fused-attention.html) contains the backward pass that :numref:`sec_lm_kernels` leaves to an exercise.
- [Efficiency in LLMs](https://alex.smola.org/posts/45-mlss-efficiency/), a summer-school tutorial by one of the authors, tells in slides what :numref:`sec_lm_workload_hardware` puts into formulas: why prefill and decode ask for different accelerators.
- The [MLCommons inference benchmarks](https://mlcommons.org/benchmarks/inference-datacenter/) define the scenarios under which published serving rates are measured. Read their rules before you set any such rate beside the frontier of :numref:`sec_lm_workload_hardware`.

**Servers, networks and collectives**

- The [Machine Learning Engineering Open Book](https://github.com/stas00/ml-engineering) of Stas Bekman has practical chapters on storage, networks and benchmarking that accompany :numref:`sec_lm_memory_tiers` to :numref:`sec_lm_collectives`, and its all-reduce benchmark is an independent check of the one that we use.
- The [NCCL user guide](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/index.html) documents the environment variables that :numref:`sec_lm_collectives` sets, and [nccl-tests](https://github.com/NVIDIA/nccl-tests) is the benchmark whose two bandwidths :numref:`sec_lm_server_paths` defines.

**Storage, power and cost**

- [The Datacenter as a Computer](https://link.springer.com/book/10.1007/978-3-031-01761-2) by Barroso, Hölzle and Ranganathan (third edition) is the standard account of a warehouse full of servers: its storage for :numref:`sec_lm_memory_tiers`, its networks for :numref:`sec_lm_networks`, and its power, cooling and total cost of ownership for :numref:`sec_lm_energy_cost`.
- [Latency Numbers Every Programmer Should Know](https://gist.github.com/jboner/2841832) is a famous list and an old one. Read it beside the tiers that :numref:`sec_lm_memory_tiers` measures, as a record of how far the numbers have moved, and never as a source for current ones.

<!-- slides -->

::: {.slide}
::: {.cover}
[Dive into Deep Learning · §22]{.kicker}

From the datasheet of a chip to the cost of a token<br>
**chips · kernels · workloads · memory tiers · servers · networks · collectives · energy and cost**
:::
:::

::: {.slide title="One Card Was Timed; a Cluster Has to Be Predicted"}
[The problem]{.kicker}

We trained on four consumer GPUs and timed a generated token on one. Four
observations on that server, each a puzzle until the chapter explains it:

| observed on the RTX 4090 cards of our server | the question behind it |
|---|---|
| decoding Qwen3-8B for one user keeps the arithmetic units busy for under 1% of a step | which number of a chip sets the speed of decoding? |
| 17 sequences of 2,048 tokens fill a card, where the ridge point asks for a batch of 164 | what does a workload run out of first? |
| the cards exchange gradients at about 2.4 GB/s over slots that carry more than 30 | where do bytes between chips lose their speed? |
| from batch 1 to 64, the energy of a token decoded by a small model falls to a nineteenth | what decides the cost of a token? |

::: {.d2l-note}
One ratio answers all four: the arithmetic done for each byte moved,
against the rate of the path that the byte has to take.
:::
:::

::: {.slide title="By the End of This Chapter You Can"}
[Goals]{.kicker}

- place an accelerator by three ratios of its datasheet, and state the
  decode floor of a full card;
- compute the intensity of a tile, and read a fused attention kernel;
- find the batch and context limits of decoding, and calibrate a model of
  a step with a known error;
- decide which bytes of a job may live in host memory or on a drive;
- read a server as a graph, and fit a latency and a bandwidth to a link;
- place each parallel axis by its ratio of communication to computation,
  and test a collective library's choice of algorithm;
- compute joules and dollars per million tokens.

**Running example:** "the box", four RTX 4090 cards in one PCIe server, and
Qwen3-8B as a configuration without weights.

**Idea:** at every level, compare the arithmetic done per byte moved with
the rate of the link the byte crosses; short messages add a fixed delay.
:::

::: {.slide title="From the Chip Outward: Four Movements"}
[Chapter map]{.kicker}

| movement | section | question |
|---|---|---|
| the chip | Accelerator Design | what did the designer spend area, power and edge on? |
| | Kernels, Tiles and Fusion | what must software do to reach the datasheet? |
| the work | Training, Prefill and Decode Workloads | which number of a chip binds each workload? |
| | Memory and Storage Tiers | which bytes may live one tier below the GPU? |
| the links | Data Paths inside a Server | which GPUs talk fast, and what does an all-to-all cost? |
| | Scale-Up Domains and Scale-Out Networks | which parallel axis can cross a network card? |
| | Collective Communication at Scale | does the library choose the right algorithm? |
| the bill | Energy, Power and Cost | what does a token cost in joules and in dollars? |
:::

::: {.slide title="Every Number Is Measured, Quoted, Computed or Pending"}
[How to read the chapter]{.kicker}

| kind | where it comes from | example |
|---|---|---|
| **measured** | our server; recorded runs, with a live check on your GPU | one large bf16 product runs within a few percent of the datasheet rate |
| **quoted** | a datasheet or a publication, with its date | A100: 1,555 GB/s of memory bandwidth, NVLink at 300 GB/s per direction |
| **computed** | a model's configuration and the rows above | a model that fills an A100 with 40 GB completes at most one decode step per 25.7 ms |
| **pending** | a prediction, what would refute it, the run that settles it | one A100; a server of eight on NVLink; two such servers on RDMA |

::: {.d2l-note}
No number of a consumer card stands in for a data-center chip. **Uses:**
the roofline, the key–value cache, the ring all-reduce. **Next:**
parallelism beyond one node measures the two numbers that the cost of
training has to assume here, the MFU on many chips and the goodput.
:::
:::
