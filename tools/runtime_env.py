"""Shared runtime environment setup for executing d2l notebooks and slides.

Provides framework-specific environment variables (thread limits, memory
caps, NVIDIA library paths) used by both run_notebooks.py and gen_slides.py.
"""

import glob as _glob
import os
import resource
import sys
from pathlib import Path


# Keywords that indicate a notebook/slide needs GPU access.
GPU_KEYWORDS = ("gpu(", "cuda", "GPU", "num_gpus", "try_gpu", "try_all_gpus",
                "device(", "/GPU:", "/device:GPU",
                "Trainer(", "d2l.train")

# Notebooks that mention GPU-related terms in prose or discussion but whose
# executable cells are CPU-only. Keep these out of the GPU scheduler bucket.
CPU_ONLY_NOTEBOOKS = {
    "chapter_mdl-linear-algebra/mdl-svd-low-rank.ipynb",
    # MDL part: tiny CPU training loops (gluon.Trainer matches "Trainer(") or
    # "GPU" appearing only in prose; every cell runs in seconds on CPU.
    "chapter_mdl-dynamics/mdl-neural-odes.ipynb",
    "chapter_mdl-dynamics/mdl-flow-matching-transport.ipynb",
    "chapter_mdl-information-theory/mdl-test-functions-transport.ipynb",
    "chapter_mdl-information-theory/mdl-mutual-information.ipynb",
    "chapter_mdl-optimization/mdl-numerical-stability-conditioning.ipynb",
    # 20.3: a normal build reads its GPU-made files (paraphrases, vectors)
    # and computes everything else on the CPU (its live embedding check
    # passes device='cpu'); "cuda" and "GPU" appear only in its regeneration
    # path, which runs through the part-runner, not the scheduler.
    "chapter_lm-data/dedup.ipynb",
    # 21.6: a normal build fits and solves on the CPU and reads its decode
    # rates from a committed file; "GPU" appears in its labels and in the
    # regeneration path (decode-rates, run by tools/lm_regen.py on a card).
    "chapter_lm-pretraining/budgets.ipynb",
}

# (framework, notebook) pairs listed in CPU_ONLY_NOTEBOOKS that nevertheless
# run on a GPU slot, for a notebook whose variants in different frameworks
# need different resources. Empty since ch. 17's Fashion-MNIST sections moved
# to GPU_ONLY_NOTEBOOKS for both frameworks (#95); kept because
# run_one_notebook.py and scan_notebook_manifests.py honour it.
GPU_FRAMEWORK_NOTEBOOKS = set()

# Whole-notebook wall-clock limit (seconds) for notebooks that legitimately run
# longer than the default 3600 s (run_one_notebook.py --timeout default). The
# limit also bounds a single cell (nbconvert's per-cell timeout). Keyed by the
# notebook path relative to _notebooks/<fw>/; applies to every framework.
# Ruling 2026-11-06 (Alex): modern topics may run longer when the pedagogy
# needs the experiment. latent-diffusion (17.7: two autoencoders and ten
# diffusion trainings, DiT-L moved to an exercise) ran 64 min PyTorch and
# 62 min JAX side by side on one shared RTX 4090 (2026-11-20), above 3600 s;
# the scaling cell then gained a second seed per point (about 18 more GPU-min
# per framework on a shared card), hence 10800 s. image-diffusion, samplers
# and design-space each ran 30-47 min on a busy shared card in direct runs
# (2026-11-20), close enough to 3600 s under scheduler contention to need
# 7200 s.
#
# No ch. 18 entry: a normal build stays near 15 min per notebook, and a
# D2L_RERUN regeneration run must finish within 30 min (ruling 2026-11-12),
# both well inside the default.
NOTEBOOK_TIMEOUTS = {
    "chapter_diffusion-models/latent-diffusion.ipynb": 10800,
    "chapter_diffusion-models/image-diffusion.ipynb": 7200,
    "chapter_diffusion-models/samplers.ipynb": 7200,
    "chapter_diffusion-models/design-space.ipynb": 7200,
    # 16.5 and 16.6 train several image GANs each; a PyTorch run took about
    # 40 min alone on one RTX 4090 (2026-11-20) and can pass 60 min when the
    # card is shared.
    "chapter_generative-adversarial-networks/dcgan.ipynb": 7200,
    "chapter_generative-adversarial-networks/conditional.ipynb": 7200,
    # 20.2's regeneration labels 22,000 documents on four vLLM servers (one
    # request at a time each, for reproducible bits), embeds 42,000 and
    # judges 200 removals in one run (about 100 min on four RTX 4090s,
    # 2026-11-21); a normal build reads the results in minutes.
    "chapter_lm-data/quality-filtering.ipynb": 10800,
    # 12.6 trains its 128- and 1,024-byte text tables for 8,000 steps (16
    # models; about two hours in PyTorch on one RTX 4090, 2026-11-23).
    "chapter_recurrent-modern/hybrids.ipynb": 14400,
    # 20.5's corpus regeneration rewrites 4.7M tokens with Qwen3.5-2B on one
    # GPU (three parts, about 50 min at batch 96, 2026-11-16 pilot); its judge
    # and proxy runs follow in a second run; a normal build takes minutes.
    "chapter_lm-data/synthetic-data.ipynb": 7200,
}

# Notebooks that must run on a GPU no matter what the keyword scan finds. The
# scan is textual, so it is unreliable in BOTH directions: a notebook that never
# names a device reads as CPU (JAX places arrays on the default backend
# implicitly), and a bare "GPU" inside a base64 output blob reads as GPU, which
# makes the answer depend on whether the notebook has been executed yet. An
# entry here settles it deterministically.
GPU_ONLY_NOTEBOOKS = {
    # ch. 17: the sections that train a U-Net, an autoencoder, a DiT or a
    # convolutional denoiser on Fashion-MNIST. Both frameworks put the model
    # and data on the GPU (PyTorch via d2l.try_gpu(), JAX on its default
    # device). On the pre-rebuild sections (2026-11-03, one RTX 4090 against a
    # CPU run with 4 threads) a GPU cut PyTorch runs 3-12x and JAX runs from
    # 7-51 min to 1-1.5 min; image-diffusion's JAX variant blew the 3600 s
    # per-cell timeout on CPU. denoising stays here although its 2-D cells are
    # CPU-class: its JAX image denoiser is too slow on a CPU slot. Measured in
    # the scheduler run of 2026-11-20 (PyTorch / JAX, minutes, one RTX 4090
    # shared by two or three of these notebooks): denoising 2 / 1.6,
    # gaussian-paths 3 / 1.7, integration 1.7 / 1.5, discrete-diffusion
    # 2.7 / 3.6, few-step 12 / 7.5, image-diffusion 49 / 31, samplers 24 / 25
    # (14 alone, JAX), design-space 48 / 34, latent-diffusion 84 / 84.
    "chapter_diffusion-models/denoising.ipynb",
    # gaussian-paths trains two 2-D models for 40k steps; integration retrains
    # them for 20k steps for its samplers (no checkpoints pass between
    # notebooks). Direct runs on one shared, busy RTX 4090 (2026-11-20):
    # gaussian-paths 267 s PyTorch / 210 s JAX, of which training 75-90 s /
    # 50-95 s per model; integration 80 s / 56 s. ~8-9 min per 40k-step model
    # on 8 CPU cores (2026-11-06).
    "chapter_diffusion-models/gaussian-paths.ipynb",
    "chapter_diffusion-models/integration.ipynb",
    "chapter_diffusion-models/image-diffusion.ipynb",
    "chapter_diffusion-models/samplers.ipynb",
    "chapter_diffusion-models/design-space.ipynb",
    "chapter_diffusion-models/latent-diffusion.ipynb",
    "chapter_diffusion-models/few-step.ipynb",
    "chapter_diffusion-models/discrete-diffusion.ipynb",
    # 16.4 trains 13 GANs on 25 Gaussians and 16.7 trains nine students and
    # an adversarial pair; the JAX tabs name no device, so the keyword scan
    # reads them as CPU, where they would train on the host (2026-11-20).
    "chapter_generative-adversarial-networks/convergence.ipynb",
    "chapter_generative-adversarial-networks/adversarial-losses.ipynb",
    # 16.1, 16.2 and 16.3 train small GANs and critics whose JAX tabs name no
    # device either; freshly generated (output-free) notebooks scanned as CPU
    # and ran JAX on the host, which also changes the JAX numbers against the
    # store's GPU runs (2026-11-20).
    "chapter_generative-adversarial-networks/gan.ipynb",
    "chapter_generative-adversarial-networks/objectives.ipynb",
    "chapter_generative-adversarial-networks/relativistic.ipynb",
    # 19.1 trains SGNS and GloVe on the GPU (a CPU run draws other random
    # numbers, so the grid agreement line holds only on the GPU).
    "chapter_lm-encoders/word-embeddings.ipynb",
}

# Per-framework thread-limiting env vars.
THREAD_LIMIT_ENV = {
    "pytorch": {
        "OMP_NUM_THREADS": "4",
        "MKL_NUM_THREADS": "4",
        "OPENBLAS_NUM_THREADS": "4",
    },
    "mxnet": {
        "OMP_NUM_THREADS": "4",
        "OPENBLAS_NUM_THREADS": "4",
        "MXNET_CPU_WORKER_NTHREADS": "4",
        "MXNET_GPU_WORKER_NTHREADS": "2",
    },
    "jax": {
        "OMP_NUM_THREADS": "4",
        "OPENBLAS_NUM_THREADS": "4",
        "TF_NUM_INTRAOP_THREADS": "4",
        "TF_NUM_INTEROP_THREADS": "2",
    },
    "tensorflow": {
        "OMP_NUM_THREADS": "4",
        "OPENBLAS_NUM_THREADS": "4",
        "TF_NUM_INTRAOP_THREADS": "4",
        "TF_NUM_INTEROP_THREADS": "2",
    },
}

# Per-framework runtime env vars (memory management, JIT flags, etc.).
FRAMEWORK_ENV = {
    "jax": {
        "XLA_PYTHON_CLIENT_MEM_FRACTION": ".40",
    },
    "tensorflow": {
        "TF_XLA_FLAGS": "--tf_xla_auto_jit=2",
    },
    "mxnet": {
        "MXNET_CUDNN_LIB_CHECKING": "0",
    },
}


# ── Output hygiene: keep terminal decoration out of the book ─────────────
# Executed-notebook output is stored as plain text and rendered into both HTML
# and a LaTeX `verbatim` block. Anything a library writes for a *live terminal*
# — ANSI colour, carriage returns, backspace-erased progress bars, absolute
# library paths — is captured verbatim and shows up as garbage in the PDF.
#
# These switches are framework-agnostic on purpose: they belong to "we are
# rendering a book", not to any one library, and they apply to every notebook,
# every framework, forever. The residue no env var can reach (flax.nnx and rich
# ignore NO_COLOR outright) is handled by tools/nbquiet/sitecustomize.py, which
# setup_framework_env() puts on PYTHONPATH below.
#
# See docs/build-system.md §3.6.
QUIET_ENV = {
    # Generic no-colour conventions. Honoured by (at least) pip, click, rich's
    # non-Jupyter path, huggingface_hub and syne-tune's loggers.
    #
    # NOTE: do NOT add FORCE_COLOR=0 here. Per force-color.org (and rich's
    # implementation) FORCE_COLOR is truthy whenever it is *present*, whatever
    # its value, so "0" forces colour ON. apply_output_hygiene() unsets it, and
    # the sitecustomize hook unsets it again after ipykernel re-adds it.
    "NO_COLOR": "1",
    "TERM": "dumb",
    "TTY_COMPATIBLE": "0",
    # tqdm: no bar at all. tqdm.std.tqdm.__init__ is @envwrap("TQDM_")-decorated,
    # so TQDM_DISABLE maps onto its `disable=` parameter for every caller
    # (tensorflow_datasets, etils, fsspec, huggingface_hub) — a \r-animated bar
    # otherwise records one line per frame.
    "TQDM_DISABLE": "1",
    # huggingface_hub keeps its own bar switch (constants.py).
    "HF_HUB_DISABLE_PROGRESS_BARS": "1",
    # syne-tune prints the absolute results folder when a tuning run finishes
    # ("Tuning finished, results of trials can be found on ..."). It defaults to
    # ~/syne-tune/, so the author's home directory ended up printed in the book.
    # syne_tune.util.experiment_path() reads this variable; a relative value
    # keeps the printed line short and machine-independent, and the results land
    # under the notebook's working directory, which is a build product.
    "SYNETUNE_FOLDER": "syne-tune",
    # TensorFlow / XLA / absl C++ logging. 3 = FATAL only. Level 2 still lets
    # ERROR through, which is where XLA's benign
    # "cuda_timer.cc:88] Delay kernel timed out: measured time has sub-optimal
    # accuracy" lands — a profiling hint, not a failure, that would otherwise
    # appear mid-chapter. Real errors surface as Python exceptions, not logs.
    # Read by TF *and* by jaxlib's CUDA plugin (both link tsl/absl logging).
    "TF_CPP_MIN_LOG_LEVEL": "3",
    # MXNet: the oneDNN storage-fallback notice is a ~700-char paragraph plus a
    # multi-kilobyte "input storage types = [default, default, …]" dump, emitted
    # once per DataLoader batch. The message documents this very variable as the
    # way to turn it off.
    "MXNET_STORAGE_FALLBACK_LOG_VERBOSE": "0",
    # MXNet: cuDNN autotuning prints a per-op notice on first use.
    "MXNET_CUDNN_AUTOTUNE_DEFAULT": "0",
}

# Env vars to suppress CUDA noise when running CPU-only (CUDA_VISIBLE_DEVICES="").
# Only apply these when GPU is deliberately hidden — NOT for GPU workloads.
CPU_ONLY_ENV = {
    "TF_CPP_MIN_LOG_LEVEL": "3",
    "JAX_PLATFORMS": "cpu",
    # MXNet bug: every autograd backward() builds placeholder contexts with
    # Context::Create(DeviceType(-1), 0); -1 passes its `dev_type & kGPU` test,
    # so CudaLibChecks() prints "GPU context requested, but no GPUs found" on a
    # host with the GPUs hidden (src/imperative/imperative_utils.h:1083,
    # include/mxnet/base.h:397, src/base.cc:48). The real fix belongs in the
    # smolix/mxnet wheel (smolix/mxnet#101); with no GPU visible the check has
    # nothing to do.
    "MXNET_CUDA_LIB_CHECKING": "0",
}

# Notebooks that use multiple GPUs or test GPU availability across devices.
# Notebooks that REORGANIZE a shared on-disk dataset (non-atomic shutil.copy
# into data/.../train_valid_test/). All four framework variants read+write the
# SAME directory under data/, so running them concurrently across frameworks
# races: one framework's half-written copy is read by another's ImageFolder /
# DataLoader → OpenCV "imdecode_ … !buf.empty()" / empty-image errors. The
# framework-interleaved scheduler made this overlap likely (it was rare/absent
# when frameworks ran one-after-another). run_one_notebook serializes these
# across frameworks with a per-notebook lock (serialize_dataset_prep), held for
# the whole run because the reorg copies and the per-epoch image reads both
# touch the shared tree throughout.
SHARED_DATA_NOTEBOOKS = {
    "chapter_computer-vision/kaggle-cifar10.ipynb",
    "chapter_computer-vision/kaggle-dog.ipynb",
    # chapter_transformers: gpt.md and kv-cache-reduction.md both download
    # the pinned GPT-2 checkpoint into data/gpt2/; scaling-laws.md downloads
    # WikiText-103 (as do gpt, kv-cache-reduction, encoders-decoders and
    # moe). The lock serializes one notebook across frameworks; different
    # notebooks do not race, because d2l.download writes atomically
    # (mkstemp, then os.replace).
    "chapter_transformers/gpt.ipynb",
    "chapter_transformers/kv-cache.ipynb",
    "chapter_transformers/scaling-laws.ipynb",
    # chapter_recurrent-modern/lstm.md trains its text models on WikiText-103
    # bytes, the data of gpt.md; linear-recurrence.md, mamba.md and hybrids.md
    # train on the same bytes.
    "chapter_recurrent-modern/lstm.ipynb",
    "chapter_recurrent-modern/linear-recurrence.ipynb",
    "chapter_recurrent-modern/mamba.ipynb",
    "chapter_recurrent-modern/hybrids.ipynb",
}

MULTI_GPU_NOTEBOOKS = {
    "chapter_builders-guide/gpus-devices-memory.ipynb",
    "chapter_computational-performance/multiple-gpus.ipynb",
}

# Notebooks that need an EXCLUSIVE, whole-box GPU reservation: every GPU the
# host has, at that GPU's full slot capacity — nothing else may share any
# card while one of these runs. Unlike MULTI_GPU_NOTEBOOKS (a fixed 2 GPUs,
# 1-2 slots each, happy to share the rest of each card with other jobs),
# these build a jax.sharding.Mesh over every jax.devices() entry in one
# process (13.6/13.8's Mesh + NamedSharding + jitted sharded-training-step
# notebooks) and therefore must see ALL physical GPUs via CUDA_VISIBLE_DEVICES
# with no other tenant preallocating VRAM on any of them. The PyTorch tabs of
# the same notebooks launch torchrun --nproc-per-node over all physical GPUs,
# so the resource class is framework-agnostic.
#
# The requirement is deliberately host-sized, not a hardcoded GPU count: on a
# 4-GPU box this reserves 4 GPUs; on a 2-GPU box it degrades to reserving both
# (matching the chapter's 2-GPU-demonstrability rule — the notebook itself
# must never hardcode 4, only len(jax.devices())). See notebook_resource()'s
# ('gpu', 'all', 'all') sentinel and Scheduler._reserve's whole-box branch.
WHOLE_BOX_NOTEBOOKS = {
    "chapter_computational-performance/multi-gpu-practice.ipynb",
    "chapter_computational-performance/fast-transformer.ipynb",
    # 22.5 and 22.7 measure the box itself: GPU-to-GPU copies, NCCL
    # collectives over every card and the host bridges they share; any other
    # tenant on any card changes the numbers (chapter 22 spec, part 1.13).
    "chapter_lm-hardware/server-paths.ipynb",
    "chapter_lm-hardware/collectives.ipynb",
}

# rel → number of GPUs this notebook takes WHOLE (every slot on each card,
# whatever the card's size), without claiming the rest of the box. For
# notebooks that size their own work to the visible cards' memory: the async
# HPO notebooks start `total_memory // 7 GB` syne-tune workers per visible
# GPU. (syne-tune itself only honours CUDA_VISIBLE_DEVICES with the patch
# that tools/check_runtime_deps.py applies to the pytorch venv.)
FULL_CARD_NOTEBOOKS = {
    # Times the memory/speed trade-offs of checkpointing and copies across two
    # GPUs; a shared card skews the timings the prose quotes.
    "chapter_builders-guide/gpus-devices-memory.ipynb": 2,
    # 11.3 times naive and cached decoding, prefill, and batched decoding;
    # sharing a card halved the PyTorch timings in one run (2026-11-02).
    "chapter_transformers/kv-cache.ipynb": 1,
    # 11.2 prints milliseconds per training step of the GPT and the RNN and
    # the seconds of the main run; in a run with two co-tenants on the card
    # (2026-11-19) both step times rose by 50 to 100%.
    "chapter_transformers/gpt.ipynb": 1,
    # 11.5 times a self-attention encoder against a Perceiver as N doubles;
    # a shared card tripled the PyTorch time at N = 8192 (2026-11-18).
    "chapter_transformers/encoders-decoders.ipynb": 1,
    # The gated-network section of the state space chapter prints
    # milliseconds per training step of recurrent and attention language
    # models side by side; co-tenants slow them unevenly (dev, 2026-11-19).
    "chapter_recurrent-modern/lstm.ipynb": 1,
    # The linear-recurrence section times one GRU, minGRU and attention layer
    # against sequence length (the cost of attention is its lesson) and
    # prints milliseconds per training step of GRU and minGRU models.
    "chapter_recurrent-modern/linear-recurrence.ipynb": 1,
    # The selective-SSM section prints milliseconds per training step of
    # Mamba, minGRU and attention language models; a co-tenant on the card
    # doubled the PyTorch Mamba step (69 to 135 ms, dev, 2026-11-19).
    "chapter_recurrent-modern/mamba.ipynb": 1,
    # The hybrid section prints milliseconds per training step of Gated
    # DeltaNet, hybrid and attention language models, and its recall sweep
    # trains ten small models; co-tenants slow both (dev, 2026-11-19).
    "chapter_recurrent-modern/hybrids.ipynb": 1,
    # 13.1-13.5 quote timings, bandwidths and peak memory measured on whole
    # cards (13.5 on two); another tenant on a card skews them.
    "chapter_computational-performance/performance-model.ipynb": 1,
    "chapter_computational-performance/hardware.ipynb": 1,
    "chapter_computational-performance/compilation.ipynb": 1,
    "chapter_computational-performance/memory-precision.ipynb": 1,
    "chapter_computational-performance/multiple-gpus.ipynb": 2,
    # 13.7 trains a 1.9-billion-parameter GPT sharded over two GPUs: about
    # 16 GiB per GPU, measured (dev, 2026-11-19), and the seconds per step
    # that the prose reads; it needs both cards whole.
    "chapter_computational-performance/sharding.ipynb": 2,
    "chapter_hyperparameter-optimization/rs-async.ipynb": 1,
    "chapter_hyperparameter-optimization/sh-async.ipynb": 1,
    # 18.1 measures bandwidth, per-token decode time and a kernel profile of
    # Qwen3.5-2B and Gemma 4 E2B (memory alone would fit two slots); a
    # co-tenant skews the timings the prose quotes (ruling 2026-11-12, Q5).
    "chapter_lm-pretrained/hf-models.ipynb": 1,
    # 18.7's capture run serves Qwen3-4B locally and sweeps concurrency;
    # continuous batching sizes its KV pool from free memory. The notebook is
    # locked, so only `make rerun-locked` reaches this entry.
    "chapter_lm-pretrained/api.ipynb": 1,
    # 19.2 times the fine-tuned encoder against 8-shot Qwen3-1.7B and stores
    # the timings of its regeneration runs; the normal build holds the fp32
    # encoder, the bf16 checkpoint, Qwen3-1.7B and score_choices' fp32 output
    # layer together (about 7 GiB), above one slot's headroom.
    "chapter_lm-encoders/bert.ipynb": 1,
    # 19.5's generator is Qwen3.5-9B in bf16: 16.7 GiB of weights, measured
    # peaks of 21.7 GiB (eight 3,300-token prompts) and 22.4 GiB (four of
    # 6,300) on an RTX 4090. The normal build generates eight answers again,
    # so it needs a whole card too. Its judging runs (D2L_RERUN=rag-judge)
    # serve Qwen3.8-27B in 4-bit weights (W4A16) with vLLM, one copy on each
    # visible card (a whole 24 GB card apiece), and are launched by hand with
    # CUDA_VISIBLE_DEVICES set, not through the scheduler.
    "chapter_lm-encoders/rag.ipynb": 1,
    # 21.4's live cell generates with SmolLM3-3B in bf16 (5.7 GiB of
    # weights) at the committed batch of 32 with a 4,096-token chat budget:
    # 16.1 GiB allocated and 20.9 GiB reserved with expandable segments (F27
    # smoke, 2026-11-28, RTX 4090), above two slots' 15 GiB; the cell takes
    # about 10.5 of the notebook's 11 minutes.
    "chapter_lm-pretraining/continued-pretraining.ipynb": 1,
    # 19.6 reads the recorded answers in a normal build, but times retrieval
    # and reranking for the text, and its regeneration runs
    # (D2L_RERUN=rag-gen-stages, rag-gen-fix) load the same generator.
    "chapter_lm-encoders/rag-failures.ipynb": 1,
    # Chapter 22's microbenchmarks and workload timings run on whole cards
    # (22.6's loopback sweeps on two); a co-tenant on a card or its PCIe link
    # skews the live checks against the committed box results.
    "chapter_lm-hardware/accelerator-design.ipynb": 1,
    "chapter_lm-hardware/kernels.ipynb": 1,
    "chapter_lm-hardware/workload-hardware.ipynb": 1,
    "chapter_lm-hardware/memory-tiers.ipynb": 1,
    "chapter_lm-hardware/networks.ipynb": 2,
    "chapter_lm-hardware/energy-cost.ipynb": 1,
}

# rel → the physical GPUs (nvidia-smi indices) a notebook must run on, for
# notebooks whose quoted numbers depend on WHICH cards they get, not only on
# how many. The scheduler reserves the notebook's usual requirement (above) on
# these GPUs only, and otherwise lets it wait. A pin that names a GPU the host
# does not have is ignored (any GPUs will do).
PINNED_GPU_NOTEBOOKS = {
    # 13.5 measures the allreduce bandwidth beta between two cards. On the
    # 4x4090 box (no peer-to-peer) it depends on the pair: ~4.9 GB/s on GPUs
    # 0,1, ~6.2 on 2,3, ~7.4 on 0,2 or 1,3 (2026-11-02); the prose quotes 0,1,
    # which is also the pair a standalone run uses.
    "chapter_computational-performance/multiple-gpus.ipynb": (0, 1),
    # 13.7 measures beta_link of an all-gather and predicts its step from
    # it; the same pair as 13.5 keeps the two sections' rates comparable.
    "chapter_computational-performance/sharding.ipynb": (0, 1),
}

# (framework, relative-path) → number of global GPU slots to hold for
# this single notebook. Used for notebooks that overflow the standard
# per-process VRAM budget. Each entry causes run_one_notebook to flock
# N adjacent slots on a single GPU instead of 1, so the notebook gets
# N × GPU_MIB_PER_LIGHT MiB of headroom.
#
# tensorflow/chapter_computer-vision/ssd.ipynb: anchor-box generation
# stacks ~1000 tensors via tf.stack/Pack and OOMs with the default 8 GB
# budget; 2 slots (~16 GB) is enough.
HEAVY_GPU_NOTEBOOKS = {
    # A5's fused-vs-naive timing cell transiently allocates ~4 GiB inside the
    # XLA arena; fine solo, OOMs when sharing a GPU at 2 slots. Run exclusive.
    ("jax", "chapter_attention/attention-at-scale.ipynb"): 2,
    # 11.3's batched decoding at b=64 compiles a ~5.5 GiB program and XLA
    # autotuning then OOMs a 1-slot (~7.5 GiB) arena. Run exclusive.
    ("jax", "chapter_transformers/kv-cache.ipynb"): 2,
    # 16.4's scoring cell generates 500 samples per run in one call
    # (f32[500,64,64,64] activations) and OOMs/fails XLA autotuning at the
    # 1-slot (~7.5 GiB) arena, deterministically on both attempts.
    ("jax", "chapter_generative-adversarial-networks/dcgan.ipynb"): 2,
    # 9.12's throughput cell takes one gradient of a four-block TinyLM at a
    # batch of 1,024 windows: XLA asks for one 5.75 GiB buffer, which a
    # 1-slot (~7.5 GiB) arena cannot hold after training. Run exclusive.
    ("jax", "chapter_optimization/practice.ipynb"): 2,
    ("tensorflow", "chapter_computer-vision/ssd.ipynb"): 2,
    # bert-pretraining: hidden=128, seq=64, batch=512 lands a
    # BatchMatMulV2 of ~512×64×128×128 that OOMs the 8 GB budget.
    ("tensorflow", "chapter_natural-language-processing-pretraining/bert-pretraining.ipynb"): 2,
    # fine-tuning: ResNet18 features at 224×224, batch=128, XLA-fused
    # train step allocates ~9.9 GiB in one go and OOMs the 8 GB budget.
    ("tensorflow", "chapter_computer-vision/fine-tuning.ipynb"): 2,
    # 7.1/7.2: AlexNet, VGG and NiN at 224×224, batch 128 peak at ~13 GiB in
    # MXNet's memory pool (PyTorch ~4 GiB); 1-slot runs OOM when sharing a GPU.
    ("mxnet", "chapter_convolutional-modern/alexnet.ipynb"): 2,
    ("mxnet", "chapter_convolutional-modern/blocks.ipynb"): 2,
    # ch. 18 (Language Models, PyTorch only): pretrained checkpoints of 0.6-4B
    # parameters in bf16. Normal-build peaks (spec part 3.5): 18.2 10.5 GB
    # (Qwen3-1.7B-Base in the port and in Transformers), 18.3 7.2 GB, 18.4
    # 5 GB, 18.5 5 GB, 18.6 8 GB; the D2L_RERUN regeneration runs reach
    # 9-13 GB (18.5's judge). Above one 7.5 GiB slot, inside two. The one
    # exception, 18.4's ARC arms (D2L_RERUN=arc-generations, 4,096-token
    # thinking), reaches 20 GB: run it on a card masked for it alone.
    ("pytorch", "chapter_lm-pretrained/d2l-checkpoint.ipynb"): 2,
    ("pytorch", "chapter_lm-pretrained/prompting.ipynb"): 2,
    ("pytorch", "chapter_lm-pretrained/scoring.ipynb"): 2,
    ("pytorch", "chapter_lm-pretrained/eval-suites.ipynb"): 2,
    ("pytorch", "chapter_lm-pretrained/interpretability.ipynb"): 2,
    # 19.3 fine-tunes the encoder into an embedder (about 5-7 GiB) next to
    # the released embedder and reranker.
    ("pytorch", "chapter_lm-encoders/text-embeddings.ipynb"): 2,
    # 20.5 generates with Qwen3.5-2B in bf16 at batch 32 (about 8 GiB) and
    # trains an 8.1M-parameter proxy (6.8 GiB peak, 2026-11-16 pilot).
    ("pytorch", "chapter_lm-data/synthetic-data.ipynb"): 2,
    # 20.6's step-0 diagnostics score Qwen3-0.6B-Base in bf16 with 155,765-id
    # logits over 1,024-token contexts: 4.0 GiB allocated, 11.2 GiB reserved
    # (2026-11-21 regeneration). Its D2L_RERUN regeneration (12-13 GiB peak
    # in the extension runs) takes a whole card: run it on a card masked for
    # it alone.
    ("pytorch", "chapter_lm-data/tokenizers.ipynb"): 2,
    # 21.4 takes a whole card (FULL_CARD_NOTEBOOKS: its live cell reserves
    # 20.9 GiB).
    # 21.5 runs the reference model at 4K and 16K tokens (100 needle windows
    # each, one prefill and eight two-token queries; 32 test windows of 16K):
    # 4.2 GiB allocated; 15.0 GiB reserved with the default allocator, 4.2
    # GiB with expandable segments (NOTEBOOK_ENV; F36 timed runs, 2026-11-28,
    # 4.0 min). One slot would hold that; two stay until a scheduler run.
    ("pytorch", "chapter_lm-pretraining/long-context.ipynb"): 2,
}


# Per-(framework, relpath) slots-per-GPU for the 2-GPU (data-parallel) notebooks
# in MULTI_GPU_NOTEBOOKS. Default is 1 slot on EACH of the 2 GPUs ("2x1");
# combos listed here need 2 slots on each GPU ("2x2") because that framework
# allocates more than one slot's worth (GPU_MIB_PER_SLOT, 7.5 GiB) on a card.
# Fill in empirically as 2x1 OOMs are observed.
TWO_GPU_SLOTS_PER = {
}


# (framework, relative-path) → environment variables for one notebook's
# kernel: framework workarounds that must be in place before the framework
# starts, and that the code guide (§7) keeps out of the notebook's cells. The
# notebook's tab notes name them for readers who run it elsewhere. A variable
# already set in the environment wins, except XLA_FLAGS, whose flags are
# appended to any already set (a notebook may append a taught flag of its own).
NOTEBOOK_ENV = {
    # 13.6: one step needs about 10 GB in one piece after many smaller arrays
    # have come and gone, and a later cell starts a second JAX process on the
    # same GPUs. The 'vmm' allocator reserves nothing up front and maps each
    # array into one contiguous range, so both succeed. NCCL's buffer
    # registration fails harmlessly on GPUs without peer-to-peer access (this
    # box); opting out keeps a warning per collective off the page.
    ("jax", "chapter_computational-performance/multi-gpu-practice.ipynb"): {
        "XLA_PYTHON_CLIENT_ALLOCATOR": "vmm",
        "NCCL_LOCAL_REGISTER": "0",
    },
    # 13.7: NCCL's buffer registration fails harmlessly on GPUs without
    # peer-to-peer access (this box) and would print a warning at every
    # collective of the sharded step.
    ("jax", "chapter_computational-performance/sharding.ipynb"): {
        "NCCL_LOCAL_REGISTER": "0",
    },
    # 13.8: XLA calls cuBLAS for the matrix products instead of generating
    # Triton kernels, which run the products of the large minibatches more
    # slowly on the RTX 4090; NCCL as above. The training check runs the
    # fp32 step at batch 512, which asks for about 13 GiB in one piece after
    # the data-parallel cells have come and gone. With PREALLOCATE=false, as
    # set for every JAX notebook, the BFC allocator grows region by region
    # and fails on that request (OOM at 12.92 GiB in two scheduler runs and
    # in a run outside the scheduler, 2026-11-20); a preallocated BFC pool
    # and the 'vmm' allocator both pass. 'vmm' maps each array into one
    # contiguous range, as in 13.6; the throughputs are unchanged (every
    # configuration within the run-to-run spread of the BFC runs).
    ("jax", "chapter_computational-performance/fast-transformer.ipynb"): {
        "XLA_FLAGS": "--xla_gpu_enable_triton_gemm=false",
        "NCCL_LOCAL_REGISTER": "0",
        "XLA_PYTHON_CLIENT_ALLOCATOR": "vmm",
    },
    # 13.1, 13.3, 13.4, 13.5, 13.8 (PyTorch) set TEARDOWN_CUPTI=1 in their
    # first cells, before the first torch.profiler session: launches after a
    # profile otherwise stay about 30% slower (12.4 -> 16.6 us per operation
    # of a tanh stack, dev, 2026-11-20). Setting it inside the process works
    # as well as setting it before the start (12.4 us after the profile).
    # 18.4: generation with KV caches of changing length leaves PyTorch's
    # caching allocator holding blocks it cannot reuse. In the D2L_RERUN
    # regeneration run tensors peaked at 10.8 GiB while the card showed
    # 20.3-20.7 GB, past the notebook's 2-slot budget (15 GiB) on a shared
    # card. Expandable segments grow one mapped range instead of caching
    # fixed-size blocks; numerics are unchanged. The cell's peak() prints the
    # reserved memory, so the next regeneration run shows the effect.
    ("pytorch", "chapter_lm-pretrained/scoring.ipynb"): {
        "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
    },
    # 18.5: the same for its regeneration run, which generates with KV caches
    # of changing length (answers, GSM-Symbolic) before the 4B judge loads.
    ("pytorch", "chapter_lm-pretrained/eval-suites.ipynb"): {
        "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
    },
    # 18.6: the Hub answers the range reads of its parquet files with an
    # X-HF-Warning header ("You are sending unauthenticated requests ...",
    # 137 columns) that huggingface_hub logs once per process; it depends on
    # the build box having no HF_TOKEN, so it is noise on the page. Errors
    # still raise.
    ("pytorch", "chapter_lm-pretrained/interpretability.ipynb"): {
        "HF_HUB_VERBOSITY": "error",
    },
    # 19.2: fine-tuning runs of changing batch shapes (each batch padded to
    # its own longest pair) and the decoder's long prompts follow each other
    # in one process; expandable segments keep the cached blocks reusable.
    ("pytorch", "chapter_lm-encoders/bert.ipynb"): {
        "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
    },
    # 19.1 and 19.3: the same X-HF-Warning as 18.6 (Qwen3-0.6B's table, the
    # sentence-transformers check); errors still raise.
    ("pytorch", "chapter_lm-encoders/word-embeddings.ipynb"): {
        "HF_HUB_VERBOSITY": "error",
    },
    ("pytorch", "chapter_lm-encoders/text-embeddings.ipynb"): {
        "HF_HUB_VERBOSITY": "error",
    },
    # 20.2: the same X-HF-Warning (the sentence-transformers check).
    ("pytorch", "chapter_lm-data/quality-filtering.ipynb"): {
        "HF_HUB_VERBOSITY": "error",
    },
    # 19.5: Qwen3.5-9B generates with prompts of changing length within 1-2
    # GiB of a 24 GB card's limit; cached fixed-size blocks would not fit.
    ("pytorch", "chapter_lm-encoders/rag.ipynb"): {
        "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
    },
    ("pytorch", "chapter_lm-encoders/rag-failures.ipynb"): {
        "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
    },
    # 21.4: the Hub's "unauthenticated requests" warning on the first
    # load_qwen3 of a fresh environment (as 21.5 and 21.6); the live cell's
    # SmolLM3 generation grows its KV cache batch by batch (as 19.5).
    ("pytorch", "chapter_lm-pretraining/continued-pretraining.ipynb"): {
        "HF_HUB_VERBOSITY": "error",
        "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
    },
    # 21.5: the Hub's X-HF-Warning (as 18.6; the regeneration's suite
    # reads). The 16K-token prompts use d2l.lc_tokenizer, whose raised
    # model_max_length leaves Transformers nothing to warn about. Expandable
    # segments: the 16K forwards leave the default allocator 15.0 GiB
    # reserved for 4.2 GiB allocated, the whole of the two slots.
    ("pytorch", "chapter_lm-pretraining/long-context.ipynb"): {
        "HF_HUB_VERBOSITY": "error",
        "OMP_NUM_THREADS": "8",
        "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
    },
    # 21.6: the Hub's X-HF-Warning on the Qwen3 config reads; the bootstrap
    # refits run on the notebook's 8 threads.
    ("pytorch", "chapter_lm-pretraining/budgets.ipynb"): {
        "HF_HUB_VERBOSITY": "error",
        "OMP_NUM_THREADS": "8",
    },
}


# Separate execution venvs. A notebook of <framework> whose chapter directory
# starts with one of the prefixes below executes in `.venv-<venv>` instead of
# `.venv-<framework>`; everything else about it stays <framework>'s: the
# `_notebooks/<framework>/` stamp, the `outputs/<framework>/` manifest, the
# EXTRA_ENV_<framework> settings and the freshness key (the framework
# package's public version). The Language Models part (chapter_lm-*) runs in
# .venv-lm, PyTorch plus Transformers/OpenAI on the same torch pin, so the rest
# of the book never carries those packages. make/notebooks.mk has one EXEC_RULE
# per entry (keep the two in step; tools/test_notebook_venvs.py checks it).
NOTEBOOK_VENVS = {
    "pytorch": (("chapter_lm-", "lm"),),
}

# Packages a separate venv adds on top of its framework whose versions the
# execution provenance records (capture_outputs.build_provenance). A change only
# warns in the audit; it never makes a notebook stale.
VENV_PROVENANCE_PACKAGES = {
    "lm": ("transformers",),
}

# Environment of every notebook that a separate venv executes; a variable
# already set in the environment wins (apply_notebook_env). HF_HOME: the
# Language Models part reads tens of GB of checkpoints and datasets from the
# Hugging Face cache. The default, ~/.cache/huggingface, may sit on a slow
# network home (on the build box it does), and a launch from a shell that
# forgot HF_HOME would download all of it again there. A leading ~ is
# expanded. docs/build-system.md §6.4.2.
VENV_ENV = {
    "lm": {"HF_HOME": "~/.cache/hf-lm"},
}


def notebook_venv(framework, rel):
    """Name of the venv (`.venv-<name>`) that executes a notebook.

    *rel* is the notebook's path below `_notebooks/<framework>/` (or the
    source path, or just the chapter directory): only its first component,
    the chapter, is read. Returns *framework* unless NOTEBOOK_VENVS maps the
    chapter elsewhere."""
    chapter = str(rel).replace("\\", "/").lstrip("./").split("/", 1)[0]
    for prefix, venv in NOTEBOOK_VENVS.get(framework, ()):
        if chapter.startswith(prefix):
            return venv
    return framework


def chapter_venv(chapter):
    """(framework, venv) of a chapter served by a separate venv, else None."""
    for framework, entries in NOTEBOOK_VENVS.items():
        for prefix, venv in entries:
            if str(chapter).startswith(prefix):
                return framework, venv
    return None


def apply_notebook_env(env, nb_path):
    """Add NOTEBOOK_ENV's variables for the notebook at *nb_path*
    (`.../_notebooks/<framework>/<chapter>/<file>.ipynb`) to *env*, and
    VENV_ENV's for the venv that executes it."""
    parts = Path(nb_path).absolute().parts
    if "_notebooks" not in parts[:-3]:
        return env
    i = parts.index("_notebooks")
    key = (parts[i + 1], "/".join(parts[i + 2:]))
    for k, v in VENV_ENV.get(notebook_venv(*key), {}).items():
        env.setdefault(k, os.path.expanduser(v))
    for k, v in NOTEBOOK_ENV.get(key, {}).items():
        if k == "XLA_FLAGS":
            env[k] = " ".join(f for f in (env.get(k, ""), v) if f)
        else:
            env.setdefault(k, v)
    return env


def notebook_resource(framework, rel, uses_gpu):
    """Resource requirement of one notebook, for the unified scheduler:

        ('cpu',)           → 1 CPU slot
        ('gpu', n, spg)    → spg GPU slots on EACH of n distinct GPUs:
                             (1,1) default 1 slot · (1,2) 2 slots on one GPU
                             (2,1) "2x1" (1 each on 2 GPUs) · (2,2) "2x2"
        ('gpu', n, 'all')  → n whole cards: every slot on each of n GPUs
        ('gpu', 'all', 'all') → whole-box: every GPU on the host, every slot
                             on each (host-sized, never a literal count —
                             resolved against the live GPU pool at reserve
                             time, see Scheduler._reserve).

    A GPU slot is GPU_MIB_PER_SLOT (7.5 GiB) of VRAM. Default is 1 slot;
    memory-heavy single-GPU notebooks (HEAVY_GPU_NOTEBOOKS) take 2 on one GPU;
    data-parallel notebooks (MULTI_GPU_NOTEBOOKS) take 2 GPUs at 1 (or 2) each;
    whole-box notebooks (WHOLE_BOX_NOTEBOOKS) take every GPU, fully.
    """
    if rel in GPU_ONLY_NOTEBOOKS or (framework, rel) in GPU_FRAMEWORK_NOTEBOOKS:
        return ('gpu', 1, 1)
    if rel in CPU_ONLY_NOTEBOOKS:
        return ('cpu',)
    if rel in WHOLE_BOX_NOTEBOOKS:
        return ('gpu', 'all', 'all')
    if rel in FULL_CARD_NOTEBOOKS:
        return ('gpu', FULL_CARD_NOTEBOOKS[rel], 'all')
    if rel in MULTI_GPU_NOTEBOOKS:
        return ('gpu', 2, TWO_GPU_SLOTS_PER.get((framework, rel), 1))
    heavy = HEAVY_GPU_NOTEBOOKS.get((framework, rel))
    if heavy:
        return ('gpu', 1, heavy)
    if uses_gpu:
        return ('gpu', 1, 1)
    return ('cpu',)


def _text_has_gpu_keywords(text):
    """Return True if text contains any GPU-related keywords."""
    return any(kw in text for kw in GPU_KEYWORDS)


def file_uses_gpu(filepath, siblings_root):
    """Return True if this file or any framework sibling uses GPU keywords.

    ``filepath`` is e.g. ``_notebooks/jax/chapter_cv/foo.ipynb`` or
    ``_slides/pytorch/chapter_cv/foo.qmd``.  ``siblings_root`` is the
    parent that contains framework directories (``_notebooks`` or
    ``_slides``).  If the PyTorch or MXNet version of the same file
    contains GPU keywords, the JAX version is GPU too.
    """
    filepath = Path(filepath)
    siblings_root = Path(siblings_root)
    try:
        _rel = filepath.relative_to(siblings_root).parts[1:]
    except ValueError:
        _rel = ()
    if _rel and Path(*_rel).as_posix() in GPU_ONLY_NOTEBOOKS:
        return True
    try:
        _fw = filepath.relative_to(siblings_root).parts[0]
    except (ValueError, IndexError):
        _fw = None
    if _rel and (_fw, Path(*_rel).as_posix()) in GPU_FRAMEWORK_NOTEBOOKS:
        return True
    try:
        text = filepath.read_text(encoding="utf-8")
    except Exception:
        text = ""
    if _text_has_gpu_keywords(text):
        return True
    try:
        rel = filepath.relative_to(siblings_root)
    except ValueError:
        return False
    parts = rel.parts  # (framework, chapter, file, ...)
    if len(parts) >= 3 and Path(*parts[1:]).as_posix() in CPU_ONLY_NOTEBOOKS:
        return False
    if len(parts) >= 2:
        for sibling in siblings_root.iterdir():
            if sibling.is_dir() and sibling.name != parts[0]:
                candidate = sibling / Path(*parts[1:])
                if candidate.is_file():
                    try:
                        if _text_has_gpu_keywords(
                                candidate.read_text(encoding="utf-8")):
                            return True
                    except Exception:
                        pass
    return False


def nvidia_lib_path(venv_root=None):
    """Build LD_LIBRARY_PATH entries from pip-installed nvidia-* packages.

    If *venv_root* is given, search that venv; otherwise use the venv
    of the current interpreter.
    """
    if venv_root is None:
        venv_root = os.path.dirname(os.path.dirname(os.path.abspath(sys.executable)))
    base = os.path.join(str(venv_root), "lib", "python*", "site-packages",
                        "nvidia", "*", "lib")
    dirs = sorted(os.path.abspath(d) for d in _glob.glob(base))
    return ":".join(dirs) if dirs else ""


NBQUIET_DIR = str(Path(__file__).resolve().parent / "nbquiet")


def apply_output_hygiene(env=None):
    """Apply QUIET_ENV and put tools/nbquiet on PYTHONPATH (idempotent).

    `env` defaults to os.environ. Unlike the resource knobs these are *assigned*,
    not `setdefault`-ed: an inherited TERM/NO_COLOR from the interactive shell
    that launched `make` is exactly what we must override, since the notebook
    child is not a terminal. `D2L_NO_QUIET=1` in the environment disables the
    whole mechanism (both the vars here and the sitecustomize patches).

    The PYTHONPATH entry makes CPython's `site` import
    tools/nbquiet/sitecustomize.py at startup in every descendant interpreter —
    nbconvert and, crucially, the ipykernel that runs the cells.
    """
    env = os.environ if env is None else env
    if env.get("D2L_NO_QUIET"):
        return env
    env.update(QUIET_ENV)
    for key in ("FORCE_COLOR", "CLICOLOR", "CLICOLOR_FORCE"):
        env.pop(key, None)
    parts = [NBQUIET_DIR]
    existing = env.get("PYTHONPATH", "")
    parts += [p for p in existing.split(os.pathsep) if p and p != NBQUIET_DIR]
    env["PYTHONPATH"] = os.pathsep.join(parts)
    return env


def setup_framework_env(framework, venv_root=None):
    """Apply framework-specific env vars to os.environ (idempotent).

    Sets thread limits, memory fractions, LD_LIBRARY_PATH for NVIDIA libs,
    output-hygiene switches (see QUIET_ENV / apply_output_hygiene), and raises
    the nproc soft limit for XLA thread pools.
    """
    apply_output_hygiene()
    for k, v in FRAMEWORK_ENV.get(framework, {}).items():
        os.environ.setdefault(k, v)
    for k, v in THREAD_LIMIT_ENV.get(framework, {}).items():
        os.environ.setdefault(k, v)
    # Signal headless capture so d2l.ProgressBoard skips its live (interactive)
    # animation frames and records exactly one final figure per cell. Interactive
    # sessions never call this, so they keep the live curve.
    os.environ.setdefault("D2L_NB_CAPTURE", "1")

    nv_libs = nvidia_lib_path(venv_root)
    if nv_libs:
        os.environ["LD_LIBRARY_PATH"] = (
            nv_libs + ":" + os.environ.get("LD_LIBRARY_PATH", ""))

    try:
        soft, hard = resource.getrlimit(resource.RLIMIT_NPROC)
        if hard > soft:
            resource.setrlimit(resource.RLIMIT_NPROC, (hard, hard))
    except (ValueError, OSError):
        pass


# ── CPU affinity helpers ──────────────────────────────────────────────
# XLA sizes its Eigen and internal thread pools from the CPU affinity mask,
# so restricting visible cores is the only reliable way to cap per-process
# thread count.

MAX_CPUS_PER_GPU_WORKER = 32
MAX_CPUS_PER_CPU_WORKER = 16

# os.sched_getaffinity is Linux-only. Off Linux (macOS/Windows) CPU pinning is
# a no-op — make_cpu_affinity_fn is only ever called with a non-None cpu_set on
# the Linux execution box — so fall back to the full CPU set just to keep this
# module importable for the CPU-only render/scan path.
try:
    _HOST_CPUS = sorted(os.sched_getaffinity(0))
except AttributeError:
    _HOST_CPUS = list(range(os.cpu_count() or 1))


def make_cpu_affinity_fn(cpu_set):
    """Return a preexec_fn that pins the child process to *cpu_set*."""
    if cpu_set is None:
        return None
    frozen = frozenset(cpu_set)
    def _set():
        try:
            os.sched_setaffinity(0, frozen)
        except (OSError, AttributeError):  # AttributeError: not Linux
            pass
    return _set


# Linux-specific belt-and-suspenders against orphan subprocesses: ask the
# kernel to deliver a signal to a child when its parent dies. Combined with
# start_new_session=True (so we can kill the whole group from the parent),
# this guarantees nbconvert / ipykernel chains can't survive their parent
# even on SIGKILL. See tools/run_one_notebook.py for the parent-side
# install_signal_handlers().
_PR_SET_PDEATHSIG = 1
try:
    _LIBC = __import__('ctypes').CDLL("libc.so.6", use_errno=True)
except OSError:
    _LIBC = None


def _prctl_pdeathsig(sig):
    if _LIBC is None:
        return
    try:
        _LIBC.prctl(_PR_SET_PDEATHSIG, sig, 0, 0, 0)
    except OSError:
        pass


def make_subprocess_preexec_fn(cpu_set=None, pdeathsig=None):
    """Compose a subprocess preexec_fn: CPU affinity + PR_SET_PDEATHSIG.

    `pdeathsig` is a signal number (e.g. signal.SIGTERM) to deliver to the
    child when this Python process dies. None disables the prctl call.
    """
    cpu_fn = make_cpu_affinity_fn(cpu_set)
    if cpu_fn is None and pdeathsig is None:
        return None
    def _setup():
        if cpu_fn is not None:
            cpu_fn()
        if pdeathsig is not None:
            _prctl_pdeathsig(pdeathsig)
    return _setup


def worker_cpu_set(worker_id, num_workers, max_cpus):
    """Return a set of CPU indices for *worker_id*.

    Distributes *max_cpus* cores per worker, strided across host CPUs so
    that adjacent workers overlap minimally.
    """
    n = len(_HOST_CPUS)
    if n <= max_cpus:
        return set(_HOST_CPUS)
    stride = n // num_workers
    start = worker_id * stride
    return {_HOST_CPUS[(start + i) % n] for i in range(min(max_cpus, n))}


# ── Stale kernel cleanup ────────────────────────────────────────────

def kill_stale_kernels(venv_dir):
    """Kill orphaned ipykernel processes from a previous run of *venv_dir*.

    After notebook/slide execution, jupyter kernels occasionally survive
    their parent nbconvert/quarto process and hold GPU memory.  This finds
    any ``ipykernel_launcher`` processes whose executable lives under
    *venv_dir* and sends them SIGKILL.  Returns the number of processes
    killed.
    """
    import signal
    venv_dir = str(Path(venv_dir).resolve())
    killed = 0
    proc_root = Path("/proc")
    if proc_root.is_dir():
        # Linux: walk /proc, matching each pid's exe against the venv.
        try:
            for entry in proc_root.iterdir():
                if not entry.name.isdigit():
                    continue
                try:
                    exe = (entry / "exe").resolve()
                except (OSError, PermissionError):
                    continue
                if not str(exe).startswith(venv_dir):
                    continue
                try:
                    cmdline = (entry / "cmdline").read_bytes().split(b"\x00")
                except (OSError, PermissionError):
                    continue
                if not any(b"ipykernel_launcher" in arg for arg in cmdline):
                    continue
                # A live nbconvert process is the parent of its kernel.  Do not
                # mistake kernels owned by another concurrent notebook run for
                # stale processes.  Genuine survivors are reparented to init
                # (or have a parent that has already disappeared).
                try:
                    status = (entry / "status").read_text()
                    ppid = int(next(line.split()[1] for line in status.splitlines()
                                    if line.startswith("PPid:")))
                except (OSError, PermissionError, StopIteration, ValueError):
                    continue
                if ppid != 1 and (proc_root / str(ppid)).exists():
                    continue
                pid = int(entry.name)
                try:
                    os.kill(pid, signal.SIGKILL)
                    killed += 1
                except OSError:
                    pass
        except (OSError, PermissionError):
            pass
        return killed

    # macOS / no /proc: find ipykernel_launcher processes via pgrep, then keep
    # only those whose command line runs this venv's python (argv[0] holds the
    # interpreter path under venv_dir).
    import subprocess
    try:
        out = subprocess.run(["pgrep", "-f", "ipykernel_launcher"],
                             capture_output=True, text=True, timeout=10).stdout
        pids = [int(x) for x in out.split() if x.strip().isdigit()]
    except Exception:
        pids = []
    for pid in pids:
        try:
            cmd = subprocess.run(["ps", "-o", "command=", "-p", str(pid)],
                                 capture_output=True, text=True, timeout=5).stdout
            parent = subprocess.run(
                ["ps", "-o", "ppid=", "-p", str(pid)], capture_output=True,
                text=True, timeout=5).stdout.strip()
        except Exception:
            continue
        try:
            ppid = int(parent)
            parent_alive = bool(subprocess.run(
                ["ps", "-o", "pid=", "-p", str(ppid)], capture_output=True,
                text=True, timeout=5).stdout.strip())
        except (ValueError, OSError, subprocess.SubprocessError):
            continue
        if (venv_dir in cmd and "ipykernel_launcher" in cmd and
                (ppid == 1 or not parent_alive)):
            try:
                os.kill(pid, signal.SIGKILL)
                killed += 1
            except OSError:
                pass
    return killed
