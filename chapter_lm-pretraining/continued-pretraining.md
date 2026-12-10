# Continued Pretraining and Mid-Training
:label:`sec_lm_continued_pretraining`

<!-- Author brief, copied verbatim from the Language Models part plan
(docs/llm/language_models_part_plan.md, "4.4 Continued Pretraining and Mid-Training · T2").
Blueprint: docs/llm/blueprints/ch04_pretraining.md section 4.5.
The plan is a specification, not book text; this comment is replaced
when the section is written.

**Idea:** A new domain is bought with forgetting of the old ones unless replay and a re-warmed schedule pay for it.
**Opening:** Qwen3-0.6B-Base continued on the book's own text for a few million tokens learns it, and a cell shows its loss on general web text rising at the same time while one item of the Chapter 1 suite drops. The reader knows warmup and decay from `sec_scheduler`; here the schedule restarts on a model that has already decayed to zero, with cold optimizer moments. The closing question is what a released model's stages look like from the outside, which the SmolLM3 reading answers.
**Teaches:**
- Re-warming and re-decaying the learning rate: a restart from a decayed checkpoint at the old peak with no warmup spikes; warmup tames cold moments; the loss bump after re-warming scales with the peak rate and heals during the decay.
- Replay as the price of retention: a mixture stream whose per-step domain counts are a seeded multinomial, exact and resumable; the forgetting-against-gain frontier, concave, with replay above the early-stopping path.
- Branching from a plateau against restoring a decayed checkpoint: the reference model's committed branch point (`lm-r2-s5100-state`) as the T1 case.
- Mid-training stages before post-training (reasoning, code, long context, a decay on high-quality data) as the production form of the same mechanism; SmolLM3-3B as the open exemplar whose stage checkpoints, configurations and logs are public.
- Reading an open trajectory: SmolLM3-3B's pretraining-stage, long-context and mid-training checkpoints scored with the Chapter 1 suite and per-domain bits per byte in one cell, read from a committed table with two checkpoints re-scored live.
**Derivation:** Forgetting against gain in a quadratic model. With domain and general Hessians $H_d$, $H_g$ and optima $\theta_d$, $\theta_g$, the replay solution at share $r$ is $\theta_r = ((1 - r)H_d + rH_g)^{-1}((1 - r)H_d\theta_d + rH_g\theta_g)$; in one dimension with $u = r h_g / ((1 - r)h_d + r h_g)$ the forgetting is $F = \tfrac12 h_g \Delta^2 (1 - u)^2$ and the gain $G = \tfrac12 h_d \Delta^2 (1 - u^2)$, so the normalized frontier is $\tilde G = 2\sqrt{\tilde F} - \tilde F$, concave with slope $1/\sqrt{\tilde F} - 1$, and early stopping traces the same curve. Smallest case: two dimensions with $H_g = \textrm{diag}(10, 0.1)$, $H_d = I$, $\theta_d = (1, 1)$, where at forgetting 0.2 replay gains 0.66 against 0.36 for early stopping. The notebook checks the one-dimensional identity to `1e-9` and the two-dimensional points at four forgetting levels.
**Notebook:**
1. Question: with and without replay, how do domain loss, general loss and the suite move when Qwen3-0.6B-Base is continued on the book corpus plus a technical corpus?
2. Model and data: `Qwen/Qwen3-0.6B-Base` (596,049,920 parameters, Apache-2.0, revision pinned) re-wrapped by `d2l.PackedGPT.adopt`; the domain stream is 90% scientific prose from the open S2ORC-derived corpus `allenai/peS2o` (ODC-By) and 10% the book corpus `d2l.book_corpus()` with every fifth section held out; FineWeb-Edu shards for replay and for the general validation loss; $T = 2048$, batch 262,144 tokens, 305 steps (80M tokens per arm), AdamW (0.9, 0.95), weight decay 0.1, warmup 10 steps then cosine to 10% of peak. Arms: A peak 1e-4 without replay; B peak 1e-4 with 25% replay; C peak 1e-5 without replay; A' is A with another data-order seed. About 3.2 to 4.1 h on one A100 40 GB plus evaluation (fallback: drop A' or 40M tokens per arm). T1: the reference model as base, 12M tokens per arm at $T = 1024$ (`lm-pes2o-12m`, `lm-fwedu-replay-12m`), arm C replaced by a branch from the plateau checkpoint with no re-warm; three seeds of arm A.
3. Check: `d2l.mix_streams` realizes the weights within three binomial standard errors over 10,000 steps and resumes exactly; the adopted model's logits match `d2l.load_qwen3` within bf16 tolerance on four sequences; the document-level cluster bootstrap recovers a synthetic 0.05-nat shift.
4. Claim that survives noise: without replay, domain loss falls and general loss rises, more at the higher rate; replay recovers most of the general-loss gap at a small cost in domain gain, with arm B above the line from the base through arm C on the frontier; differences below the seed arm's spread are "not resolved". Equal-token accounting is stated: B's 60M domain tokens against A at 60M.
5. SmolLM3 cell on a committed artifact: `lm-smollm3-trajectory-v1` (per-item suite scores and per-domain bits per byte for the ends of pretraining stages 1, 2 and 3, the two long-context stages and the mid-training checkpoint, all branches of `HuggingFaceTB/SmolLM3-3B-checkpoints`, Apache-2.0, revisions pinned), with two checkpoints re-scored live at T1 (about 6 GB each in bf16, within a 15 GiB slot).
6. Reused: `d2l.EvalSuite`, `d2l.paired_bootstrap`, `d2l.bits_per_byte`, `d2l.PackedStream`, `d2l.pretrain`, `d2l.load_reference_model(step=5100)`.
**Figures:** `fig_lm_replay_tradeoff` (plot: domain gain against forgetting for the arms and the base, with the quadratic frontier); `fig_lm_smollm3_stages` (plot: suite accuracy and per-domain bits per byte across the SmolLM3 stage checkpoints); `fig_lm_cpt_curves` (plot: domain, general and book losses against tokens for the three arms, with the re-warm bump).
**Restate / forward:** `sec_scheduler` (warmup tames a cold optimizer state, which a restart recreates; the plateau can be branched); `subsec_adamw-memory` (the moments restored from the branch point are what makes the branch cheap). Forward: none.
**Exercises:** 5 to 7. Derive: the frontier's concavity; the warmup excess in the noise-ball model ($O(\eta^2)$ against $O(\eta)$); the cold-moment spike with no warmup. Measure: forgetting against replay share at $\{0, 0.1, 0.25, 0.5\}$ at T1; the bump against peak rate. Open: a mid-training mixture for long context, as the bridge to 4.5.
**Writer notes:**
- Tokenizations and documents must be identical across arms; replay tokens are not domain tokens; restoring a decayed checkpoint at the old peak with no re-warm is the pitfall the opening shows; four passes over the book corpus overfit it, so report the held-out sections separately; Qwen3's vocabulary needs `uint32` shards, regenerated by a script and not hosted (the T1 slices are hosted).
- The SmolLM3 reading (2026-11-24) replaces the earlier plan's Olmo 3 7B checkpoints and the blueprint's OLMo 2 revisions (`allenai/OLMo-2-0425-1B` stage checkpoints): SmolLM3-3B is already the part's NoPE row (14.4), fits a T1 slot, and publishes everything the cell needs. `HuggingFaceTB/SmolLM3-3B-checkpoints` (verified 2026-11-24) has one branch per checkpoint: `stage1-step-*` to `stage3-step-*` every 40,000 steps (94.4B tokens), `lc-4k-to-32k-step-*` and `lc-32k-to-64k-step-*`, and `it-mid-training`, `it-SFT`, `it-soup-APO` and `it-LC-expert` for post-training; the stage configurations with their data weights are the `HuggingFaceTB/smollm3-configs` dataset, and the training logs are public on Weights & Biases. The cell scores the base-model branches; the post-training branches are named once, as the stages that follow. The comparison with the reference model is not an ablation (five things differ); the cell reads capability against bits per byte on offset curves.
- Fallback if `d2l.PackedGPT.adopt` fails the 1.2 name check: train the Hugging Face `Qwen3ForCausalLM` with `position_ids` (document masks then need the packed FlashAttention path; without it, train unmasked and say so).
- Licences: peS2o (ODC-By, verified 2026-10-29) and FineWeb-Edu shards ship with attribution; peS2o has no field metadata, so "technical" means scientific prose; Chapter 3's mathematics and code pools are the alternatives.
- Do not re-teach: schedules and branching (`sec_scheduler`, `subsec_scheduler-branching`), the noise-ball argument (`sec_sgd`), the data mixture (3.4). New here: re-warming, replay as an exact stream, the frontier, stages, the open trajectory.
- Blueprint: ch04 §4.5 (arms, budgets, D1 and D2, `tab_lm_cpt_stages` with OLMo 2, SmolLM3, Llama 3 and Qwen3 stages; the stage table stays, with Olmo 3 in place of OLMo 2 and SmolLM3 as the exemplar row).
**Sources:**
- Papers: [Don't Stop Pretraining](https://arxiv.org/abs/2004.10964) (domain- and task-adaptive pretraining); [Simple and Scalable Strategies to Continually Pre-train Large Language Models](https://arxiv.org/abs/2403.08763) (re-warming, re-decaying and replay at scale); [Olmo 3](https://arxiv.org/abs/2512.13961) (another open run with stage checkpoints and logs, cited for its stage table row); [2 OLMo 2 Furious](https://arxiv.org/abs/2501.00656) (the two-stage recipe with a decay on a curated mixture); [The Llama 3 Herd of Models](https://arxiv.org/abs/2407.21783) (annealing on high-quality data); [Qwen3 Technical Report](https://arxiv.org/abs/2505.09388) (general, reasoning and long-context stages).
- Code and documentation: [OLMo-core](https://github.com/allenai/OLMo-core) (the stage configurations as code); [SmolLM3-3B-checkpoints](https://huggingface.co/HuggingFaceTB/SmolLM3-3B-checkpoints) (the stage checkpoints of the trajectory, one branch each) and [smollm3-configs](https://huggingface.co/datasets/HuggingFaceTB/smollm3-configs) (the stage configurations); [Tulu 3 SFT mixture](https://huggingface.co/datasets/allenai/tulu-3-sft-mixture) (named once as the post-training stage that follows).
- Courses, tutorials and blogs: [SmolLM3 blog](https://huggingface.co/blog/smollm3) (the documented three-stage recipe whose checkpoints the cell reads); [SmolLM3 training logs](https://wandb.ai/huggingface/SmolLM3-training-logs) (the run's public logs); [Olmo 3 release post](https://allenai.org/blog/olmo3) (the model flow with every stage public).
-->

<!-- Placeholder (prose): opening. The reader has a pretrained base model (Qwen3-0.6B-Base) and a target domain: reasoning traces, a question followed by a long think-aloud solution in chat markers (the base already predicts them better than web text, about 1.3 against 2.5 nats/token in the fix-pass probe; quote the arms' own step-0 numbers. The probe scored each conversation's first 2,048 tokens, question in view; the held-out trace set scores higher for the base, about 1.67 in the F22 pilot, because its documents run up to about 17K tokens and are cut into 2,048-token windows, so most windows start mid-trace with neither the question nor the earlier reasoning in view: say that the campaign's trace loss is mostly a no-context mid-trace loss, F22 review finding 2) (ruling 2026-11-25 ~16:30: traces, which every reader can read; the book is no longer trained, only evaluated). Continue its training for a few million tokens and the held-out trace loss falls, while the loss on general web text rises and the suite moves; the cell below shows arm A of this section's runs at its first suite evaluation (15 steps, 3.9M tokens). The reader knows warmup and decay (sec_scheduler); here the schedule restarts on a model that has already decayed, with cold optimizer moments. Opening question: with and without replay, how do domain loss, general loss and the suite move, and what does a released model's sequence of stages look like from outside? -->

```{.python .input #continued-pretraining-imports}
%%tab pytorch
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

```{.python .input #continued-pretraining-imports-extra}
%%tab pytorch
import pandas as pd
```

```{.python .input #continued-pretraining-opening}
%%tab pytorch
runs = d2l.cpt_qwen_runs()
look = runs.logs.set_index(['arm', 'step']).reindex([('base', 0), ('A', 15)])
suite = d2l.suite_mean(runs.items).reindex([('base', 0), ('A', 15)])
trace, web = look['domain_loss'].to_numpy(), look['general_loss'].to_numpy()
print(f'after {look["tokens"].iloc[1] / 1e6:.1f}M trace tokens (arm A): '
      f'held-out trace loss {trace[0]:.2f} → {trace[1]:.2f} nats/token')
print(f'general web text: {web[0]:.2f} → {web[1]:.2f}')
print(f'suite ({len(d2l.CPT_TASKS)} tasks, mean accuracy): '
      f'{100 * suite.iloc[0]:.1f}% → {100 * suite.iloc[1]:.1f}%')
```

<!-- Placeholder (prose): read the three lines (quote them at the printed precision); the section's question and its plan: the schedule (re-warming), the data (replay as an exact mixture, the forgetting frontier), the four arms at T2 and the branch point at T1, then the stages of a released model (SmolLM3). Licence note for OpenThoughts3-1.2M and NuminaMath-CoT (both Apache-2.0; attribution text and NuminaMath's upstream sources in the manifest), FineWeb-Edu (ODC-By) and the book (CC BY-SA 4.0). -->

<!-- WRITER: short component replaced (run 4, author ruling 2026-12-09): NuminaMath-CoT is gone. The licence note now covers OpenThoughts3-1.2M (Apache-2.0), the short solutions generated by Qwen3-8B (Qwen/Qwen3-8B @b968826d, Apache-2.0, non-thinking mode, with tools/gen_cpt_short.py, kept only when the answer matches the reference) on the training problems of GSM8K (MIT), MATH (MIT) and AQuA-RAT (Apache-2.0), FineWeb-Edu (ODC-By) and the book (CC BY-SA 4.0); attribution text and the short component's provenance are in the manifest (v6). -->

## Re-warming and the Cold Optimizer

<!-- Placeholder (prose): restate sec_scheduler in one sentence (warmup tames a cold optimizer state; a decayed model sits in a narrow valley). A restart from a decayed checkpoint creates both conditions at once: fresh AdamW moments (Qwen3 ships none) and a learning rate jumping from about zero to a peak. The noise-ball picture (sec_sgd) in one sentence: the loss excess scales with the rate, so re-warming costs a bump that the re-decay heals. Branching from a plateau checkpoint (subsec_scheduler-branching) keeps the moments (subsec_adamw-memory): the T1 branch arm tests it in the third section. -->

### Gain Against Forgetting in a Quadratic Model

<!-- Placeholder (prose): the derivation (brief's Derivation): domain and general quadratics, replay solution theta_r, the 1-D normalized frontier G = 2 sqrt(F) - F (concave, slope 1/sqrt(F) - 1), early stopping traces the same curve in 1-D; in 2-D with H_g = diag(10, 0.1), H_d = I, theta_d = (1, 1), theta_g = 0 replay moves along the flat direction of the general loss first and beats early stopping. Proposition/proof style, short. -->

```{.python .input #continued-pretraining-quadratic}
%%tab pytorch
r = np.linspace(0, 1, 1001)  # 1-D: theta_g = 0, theta_d = 1, h_g = 10, h_d = 1
th = (1 - r) / ((1 - r) + 10 * r)  # the replay solution at share r
F1, G1 = th ** 2, 1 - (1 - th) ** 2  # normalized forgetting and gain
err = np.abs(G1 - (2 * np.sqrt(F1) - F1)).max()
h, th_d = np.array([10.0, 0.1]), np.array([1.0, 1.0])  # diag(H_g), theta_d
r = np.linspace(0, 1, 200_001)[:, None]
paths = {'replay': (1 - r) * th_d / ((1 - r) + r * h),  # argmin of the mix
         'early stopping': (1 - r) * th_d}  # gradient flow on L_d from 0
forget = {k: 0.5 * (h * th ** 2).sum(1) for k, th in paths.items()}
gain = {k: 1 - 0.5 * ((th - th_d) ** 2).sum(1) for k, th in paths.items()}
at = lambda k, f: np.interp(f, forget[k][::-1], gain[k][::-1])
print(f'1-D frontier identity: max error {err:.1e}')
print('forgetting  replay gain  early-stopping gain')
for f in (0.05, 0.1, 0.2, 0.4):
    print(f'{f:>10}  {at("replay", f):11.3f}  {at("early stopping", f):19.3f}')
assert err < 1e-9
assert (round(at('replay', 0.2), 2), round(at('early stopping', 0.2), 2)) == (
    0.66, 0.36)
keep = {k: forget[k] <= 0.5 for k in paths}
d2l.plot([forget[k][keep[k]] for k in paths],
         [gain[k][keep[k]] for k in paths], 'forgetting', 'domain gain',
         legend=list(paths))
```

<!-- Placeholder (prose): define both axes first: the gain is normalized (the domain loss's excess at the base, L_d(0) = 1, so gain 1 means the domain optimum), while the forgetting is the general loss's rise in its own units (not normalized: L_g(theta_d) = 5.05 in the 2-D model), so the table's numbers depend on that choice. Then read the table: at forgetting 0.2 replay keeps 0.66 of gain against 0.36 for early stopping (quote the printed values); why (replay spends its forgetting along the general loss's flat direction); the frontier is concave, so the first units of forgetting buy the most gain. What the model leaves out (curvature changes, data overlap); the real arms test whether replay lands above the line from the base through the low-rate arm. -->

## Replay as an Exact Mixture and the Forgetting Frontier

<!-- Placeholder (prose): replay mixes general data into the domain stream. A naive mixture samples documents with probability r and drifts; this one draws each step's per-stream counts from a multinomial seeded by (seed, step), takes each stream's next windows in that stream's own permuted order (the order PackedStream uses), and keeps per-stream cursors as prefix sums computed from the seed alone, so the state is (seed, step) and a resumed run reads the same batches. Restate the data mixture of sec_lm_data_mixtures in one sentence. -->

```{.python .input #continued-pretraining-mixstream}
%%tab pytorch
class MixStream:  #@save
    """Batches of global_batch windows from several streams: step s draws
    each stream's count from a multinomial seeded by (seed, s) and takes
    that stream's next windows; the cursors follow from the seed alone."""
    def __init__(self, streams, weights, global_batch, seed=0, rank=0,
                 world=1):
        self.streams, self.global_batch = streams, global_batch
        self.weights = np.asarray(weights, dtype=float) / np.sum(weights)
        self.seq_len = streams[0].seq_len
        self.eos_id = streams[0].shards.eos_id
        self.seed, self.rank, self.world, self.step = seed, rank, world, 0
        self._cum = np.zeros((1, len(streams)), dtype=np.int64)

    def counts(self, step):
        rng = np.random.default_rng([self.seed, step])
        return rng.multinomial(self.global_batch, self.weights)

    def cursors(self, step):
        """Windows each stream has given before step (prefix sums)."""
        while len(self._cum) <= step:  # extend the table, doubling it
            n = len(self._cum)
            c = np.stack([self.counts(s) for s in range(n - 1, 2 * n - 1)])
            self._cum = np.concatenate([self._cum,
                                        self._cum[-1] + c.cumsum(0)])
        return self._cum[step]

    def batch(self, step):
        W = np.concatenate([d2l._stream_windows(s, int(a), int(k)) for s, a, k
                            in zip(self.streams, self.cursors(step),
                                   self.counts(step))])
        W = W[np.random.default_rng([self.seed, step, 1]).permutation(len(W))]
        return d2l._window_batch(W[self.rank::self.world], self.eos_id)
```

```{.python .input #continued-pretraining-mix-streams}
%%tab pytorch
def mix_streams(streams, weights, global_batch, seed=0, rank=0,  #@save
                world=1):
    """A MixStream: global_batch windows per step from streams in the
    shares weights (rank's slice of each batch)."""
    return MixStream(streams, weights, global_batch, seed, rank, world)
```

<!-- Placeholder (prose): the library adds state_dict/load_state_dict (seed, step and the streams' layouts) and iteration. The check: two stand-in streams (the FineWeb-Edu validation shard under two data seeds) mixed 3:1 at 128 windows per step; the realized share over 10,000 steps against three binomial standard errors; a run that stops after 4,321 steps and resumes from its state reads the same next 100 batches. -->

```{.python .input #continued-pretraining-mix-check}
%%tab pytorch
val = d2l.reference_shards('val')
streams = lambda: [d2l.PackedStream(val, 256, 128, seed=s) for s in (0, 1)]
mix = d2l.mix_streams(streams(), (0.75, 0.25), 128)
counts = np.stack([mix.counts(s) for s in range(10_000)])
share = counts[:, 1].sum() / counts.sum()
se = math.sqrt(0.25 * 0.75 / counts.sum())
print(f'replay share over 10,000 steps: {share:.5f} (target 0.25, '
      f'3 SE = {3 * se:.4f})')
mix.step = 4_321  # a run that stopped here saved mix.state_dict()
resumed = d2l.mix_streams(streams(), (0.75, 0.25), 128)
resumed.load_state_dict(mix.state_dict())
a, b = iter(mix), iter(resumed)
same = all(torch.equal(next(a)['input_ids'], next(b)['input_ids'])
           for _ in range(100))
print(f'resumed at step 4,321: next 100 batches '
      f'{"identical" if same else "DIFFERENT"}')
assert abs(share - 0.25) < 3 * se and same
```

<!-- Placeholder (prose): claim 2: read the two lines at their printed precision (the realized share within three standard errors of 0.25; the resumed stream identical for 100 batches), and say why it matters for the arms: B's replay share is exact at every step, not on average, and a run that stops and resumes reads the batches it would have read. -->

### Measuring Gain and Forgetting

<!-- Placeholder (prose): the two numbers per arm: domain gain = base loss minus arm loss on the domain validation set, forgetting = arm loss minus base loss on the general set, both in nats per token. Each is a ratio (summed NLL over scored tokens), and tokens within a document are correlated, so the interval resamples whole documents; base and arms share each set's resamples, which makes the differences paired. -->

```{.python .input #continued-pretraining-forgetting-gain}
%%tab pytorch
def forgetting_gain(base, docs, n_boot=2000, seed=0):  #@save
    """Per arm: domain gain (base minus arm loss on the domain set) and
    forgetting (arm minus base loss on the general set), in nats per token,
    with 95% intervals from resampling documents (the same resamples for
    the base and every arm); fg.attrs['draws'] keeps the replicates."""
    draws = {}
    for i, (s, key, sign) in enumerate((('domain', 'gain', 1),
                                        ('general', 'forget', -1))):
        ids = base.loc[base['set'] == s, 'doc_id'].to_numpy()
        if len(ids) == 0:  # a pending result
            continue
        idx = np.stack([*d2l.cluster_resample(ids, n_boot, seed + i),
                        np.arange(len(ids))])  # the point estimate last
        def loss(df):  # token-weighted: summed NLL over scored tokens
            d = df[df['set'] == s].set_index('doc_id').loc[ids]
            nll, n = d['sum_nll'].to_numpy(), d['n_tokens'].to_numpy()
            return nll[idx].sum(1) / n[idx].sum(1)
        for arm, df in docs.groupby('arm', sort=False):
            draws.setdefault(arm, {})[key] = sign * (loss(base) - loss(df))
    rows = [dict(arm=arm, **{f'{k}{q}': v for k, x in d.items() for q, v in
                             zip(('', '_lo', '_hi'), (x[-1], *np.percentile(
                                 x[:-1], [2.5, 97.5])))})
            for arm, d in draws.items()]
    fg = pd.DataFrame(rows, columns=['arm', 'gain', 'gain_lo', 'gain_hi',
                                     'forget', 'forget_lo', 'forget_hi'])
    fg.attrs['draws'] = draws
    return fg
```

<!-- Placeholder (prose): the check on synthetic documents: 400 documents per set with lengths from 100 to 3,000 tokens and per-document losses around 2.5 nats; the arm is 0.05 nats per token better on the domain set (with per-document noise) and unchanged on the general set. -->

```{.python .input #continued-pretraining-estimator-check}
%%tab pytorch
rng = np.random.default_rng(0)
n_tok = rng.integers(100, 3000, 800)
per_tok = 2.5 + 0.3 * rng.standard_normal(800)
synth = pd.DataFrame(dict(set=np.repeat(['domain', 'general'], 400),
                          doc_id=np.tile(np.arange(400), 2), n_tokens=n_tok,
                          sum_nll=per_tok * n_tok))
shift = np.where(synth['set'] == 'domain', 0.05, 0.0)
noise = 0.05 * rng.standard_normal(800) * (synth['set'] == 'domain')
arm = synth.assign(arm='X', sum_nll=(per_tok - shift + noise) * n_tok)
est = d2l.forgetting_gain(synth, arm).iloc[0]
print(f'planted 0.050: estimated {est.gain:.3f} '
      f'[{est.gain_lo:.3f}, {est.gain_hi:.3f}]')
assert est.gain_lo < 0.05 < est.gain_hi
```

## The Four Arms on Qwen3-0.6B-Base, and the Branch Point at T1

<!-- Placeholder (prose): the base: Qwen3-0.6B-Base (596,049,920 parameters, Apache-2.0) re-wrapped by PackedGPT.adopt so that the training loop of sec_lm_reference_model runs on it with document masks. The check: without a context the adopted model reproduces load_qwen3's logits; with a one-document mask (the packed attention path) it matches the causal path within bf16 rounding. Fallback named in the brief if adopt failed (it does not; say so only if the output shows otherwise). -->

```{.python .input #continued-pretraining-adopt}
%%tab pytorch
qwen = d2l.load_qwen3('Qwen/Qwen3-0.6B-Base', device=d2l.try_gpu())
packed = d2l.PackedGPT.adopt(qwen)
X = d2l.qwen3_val_tokens(n=4, T=512).to(d2l.try_gpu())
one_doc = d2l.PackCtx(torch.zeros_like(X, dtype=torch.int32),
                      torch.arange(512, device=X.device).int().expand_as(X))
with torch.no_grad():
    ref, plain, masked = qwen(X), packed(X), packed(X, one_doc)
nll = lambda z: F.cross_entropy(z[:, :-1].flatten(0, 1).float(),
                                X[:, 1:].flatten())
print(f'adopt, no context: '
      f'{"identical logits" if torch.equal(ref, plain) else "DIFFERENT"}')
print(f'adopt, one-document mask vs causal: loss {nll(masked):.4f} vs '
      f'{nll(plain):.4f} nats/token (bf16)')
assert torch.equal(ref, plain) and abs(nll(masked) - nll(plain)) < 2e-2
del qwen, packed, ref, plain, masked
d2l.lm_free()
```

<!-- Placeholder (prose): the data (ruling 2026-11-25 ~16:30: reasoning traces, which every reader can read; recipe 2, author ruling 2026-11-29, option d). The domain stream is reasoning traces, one document per conversation in ChatML markers with the content verbatim (the question, then the assistant's reply opening a <think> block; not Qwen3's full chat template), so the arms are a small causal twin of SmolLM3's reasoning stage. It mixes two sources (licences and attribution in the manifest). About 60% of its tokens are complete traces of at most 8,192 tokens from all 120 files of OpenThoughts3-1.2M (Apache-2.0). About 40% are short worked solutions from NuminaMath-CoT (Apache-2.0; its gsm8k, MATH, Orca-Math and synthetic-math sources), wrapped the same way: the solution inside the think block, then the boxed answer alone. Why the mix: on recipe 1 (long complete traces only, mean about 11K tokens) the arms learned to think at length but not to stop on an easy problem; at 16,384 tokens almost every GSM8K reply ran to the budget. Mixing long and short chains teaches small models when to stop (Li et al. 2025, Small Models Struggle to Learn from Strong Reasoners, arXiv:2502.12143, "Mix Distillation"). Complete traces only (author ruling 2026-11-28: a truncated trace teaches a reply that never closes its thinking block): every training document closes </think>. Quote the manifest's counts: 98,238 documents, 84.0M tokens (9,798 OpenThoughts3 traces, 50.4M; 88,440 NuminaMath solutions, 33.6M); by tokens math / science / code 58 / 35 / 7%, since OpenThoughts3's complete short traces are mostly science. Decontaminated against GSM8K test and MATH-500 (13-gram, plus exact matches for problems shorter than 13 words; quote the counts) and against the held-out questions. The held-out traces are recipe 1's, unchanged: 500 OpenThoughts3 conversations whose questions no training document asks (question-disjoint; 61% math, 13% code, 27% science; their 50-gram overlap with training is 0.01%). val is their first 2.2M tokens (196 conversations), so the trace-domain loss measures long-trace fit, which is the part of the mix that the 40% short solutions dilute. The arms see about 84M trace tokens once each, with no repetition. The book is no longer trained: only its held-out sections are evaluated (old-domain technical prose). Replay and the general validation set are FineWeb-Edu as before. Qwen3's vocabulary needs uint32 shards, which a script regenerates; a normal run reads the committed summary below and opens no shard. -->

<!-- WRITER: short component replaced (run 4, author ruling 2026-12-09): the 40% are no longer NuminaMath-CoT's (its orca_math and synthetic_math problems were written by GPT-4/GPT-4-Turbo, and GPT-4o rewrote every solution). They are short chain-of-thought solutions generated locally by Qwen3-8B (Apache-2.0, non-thinking mode, Qwen's documented math prompt and sampling settings) on human-written problems with known answers: GSM8K train (MIT; problems by human problem writers), MATH train (MIT; competition problems via AoPS) and AQuA-RAT train (Apache-2.0; GMAT/GRE-prep seed problems and crowd-written variants, only items whose answer is one number, shown without the options); a solution is kept only when its boxed answer matches the reference (rejection sampling). The teacher's text is kept verbatim inside the same wrap (it writes markdown headings and bold; the teacher's text unchanged, no restyling). The short component takes GSM8K and MATH first, all their verified solutions (distinct reasoning paths per problem, as in rejection-sampling fine-tuning, Yuan et al. 2023), and AQuA-RAT, the noisiest source, fills the rest, distinct problems first. A solution that shares a 13-gram with GSM8K test or MATH-500 is dropped too. Every filter, the 60:40 ratio, the held-out set and val_domain are unchanged. All counts quoted above (98,238 documents, 88,440 NuminaMath solutions, the domain shares, the decontamination counts) come from manifest-v5 and must be re-read from manifest-v6. The table header "Qwen tokens" is now "tokens" (the new licence pair "Apache-2.0, MIT" pushed the row past the 100-column page width): say once that the counts are Qwen3 tokens. -->

```{.python .input #continued-pretraining-data}
%%tab pytorch
data = d2l.cpt_data('t2')
print(data.table.rename(columns=dict(documents='docs')).to_string(
    index=False, formatters={'docs': '{:,}'.format,
                             'tokens': '{:,}'.format}))  # Qwen tokens
```

### The Arms

<!-- Placeholder (prose): the arm protocol as a markdown table (T = 2,048; 128 x 2,048 = 262,144 tokens per step; 305 steps = 79,953,920 tokens; AdamW (0.9, 0.95), eps 1e-8, weight decay 0.1, clip 1.0; no z-loss, since the base was not trained with the book's z-loss; bf16 autocast with fp32 master weights; loss chunk 2,048; document masks; warmup 10 steps then cosine to 10% of the peak; fresh AdamW moments). Arms: A peak 1e-4 without replay; B peak 1e-4 with 25% replay; C peak 1e-5 without replay; A′ is A under another data seed, the yardstick for "not resolved". Evaluations: every 3 steps for the first 30 (the bump), then every 15 on 0.5M tokens of each validation set; at the end the full sets (2M tokens each), the suite with full item sets and GSM8K in two formats (500 items each, base and every arm). The domain stream is the reasoning traces alone, mixed with replay in the shares (1 − r, r); the book is never trained. Each arm's job folder records its configuration, its base and its data (the manifest's layout hashes), so a folder trained on another corpus is refused. Runtime on the 4090s and the A100 package (the campaign's measured numbers). -->

```{.python .input #continued-pretraining-arms}
%%tab pytorch
ARMS = {'A': dict(peak_lr=1e-4, replay=0.0, data_seed=0),
        'B': dict(peak_lr=1e-4, replay=0.25, data_seed=0),
        'C': dict(peak_lr=1e-5, replay=0.0, data_seed=0),
        'A′': dict(peak_lr=1e-4, replay=0.0, data_seed=1)}
runs = d2l.cpt_arms(ARMS, base='Qwen/Qwen3-0.6B-Base', tokens=80_000_000,
                    seq_len=2048, batch_tokens=262_144, warmup=10,
                    final_frac=0.1)
cols = {'arm': 'arm', 'domain_loss': 'trace loss',
        'general_loss': 'general loss', 'book_loss': 'book loss',
        'suite': 'suite mean', 'gsm8k_chat': 'GSM8K chat'}
percent = lambda v: '–' if pd.isna(v) else f'{100 * v:.1f}%'
print(runs.table[list(cols)].rename(columns=cols).to_string(
    index=False, float_format='{:.3f}'.format,
    formatters={'suite mean': percent, 'GSM8K chat': percent}))
d2l.plot_cpt_curves(runs)
```

<!-- Placeholder (prose): read the table and the curves (claim 4): without replay the held-out trace loss falls and the general loss rises, more at the higher rate (A against C); quote the differences only where they exceed the A/A′ spread, else "not resolved". The held-out book (never trained, old-domain English technical prose) is a second general set: say whether it moves with FineWeb-Edu. GSM8K is read in the next cell. -->

### What the Arms Learned, on a Test Set

<!-- Placeholder (prose): a lower loss on held-out traces is not yet a skill. GSM8K (chapter 18) asks the question directly, in two formats: the 8-shot completion format of a base model (chapter 18's gsm8k_cot, 256 new tokens) and one ChatML user turn with room to think (16,384 new tokens), the format of the traces; the same 500 items for every model; the completion format decodes greedily, the chat format samples one reply per item with Qwen3's thinking-mode settings (temperature 0.6, top-p 0.95, top-k 20, a seed per item, so a re-run with the same batches reproduces it; author ruling 2026-11-29: greedy chat replies loop verbatim from about their 600th token, at 4,096 and 16,384 tokens alike); the answer is the boxed number (else the last number) after the reply's </think>, and a reply cut at the budget or one that never closes its think block counts as no answer (the pre-registered "chat" column). The "forced" column (budget forcing, s1, Muennighoff et al. 2025; F21 review finding 1) closes the think block of such a reply, adds "The final answer is \boxed{" and lets the model write the number (greedily, at most 32 tokens): every item then has an answer, and "cut" says how many needed the push. Author ruling 2026-11-28 (option c), budget raised to 16,384 on 2026-11-29: claim 13 reads the pre-registered "chat" column; the cell reports, per model, the share of replies that hit the budget or lack </think> ("chat cut", "chat no </think>"). The training traces are complete (they all close </think>), so an arm is not taught to think past the budget by truncated traces; the columns still show whether it does, and "8-shot chat tokens" shows chat markers leaking into the completion format (Olmo 3 §3.5.4). Claim 13: quote changes against the base only where the paired interval excludes 0; "no measurable change at 80M tokens" if none does; a chat drop that comes with more never-closed think blocks than the base's is a format effect (the arm thinks past the budget), not forgetting; a completion drop that comes with chat tokens is a format effect. Under the T1 fallback the cell prints one line (GSM8K is scored for the Qwen arms only). -->

<!-- WRITER: run 4 (author ruling 2026-12-09): 8-shot generation now stops at 'Q:', the document end and every chat marker (<|im_start|>, <|im_end|>, <think>, </think>), as lm-evaluation-harness's gsm8k-cot stops at <|im_end|>. This changes only where a reply ends (its stored text, new_tokens and cut), not the scored text, the accuracies or the leak share: the scorer already read only the text before the first marker, and "8-shot chat tokens" is the same share as before (replies that ended at a chat marker). The cell prints a third table: per arm the number of leaked items and the 8-shot change against the base separately on the leaked items and on the others (whole points, paired 95% interval, '–' under 10 items). Compare the two columns before calling a completion drop "a format effect" (run 4 plan: on the v3 arms the leaked items were not less accurate than the others). -->

```{.python .input #continued-pretraining-gsm8k}
%%tab pytorch
tables = d2l.gsm8k_tables(runs.gsm8k)
if tables is None:  # the T1 stand-in
    print('GSM8K: scored for the Qwen arms only')
else:
    print(tables[0].to_string(index=False))
    print('change against the base, points [95% CI, paired items]')
    print(tables[1].to_string(index=False))
    print(tables[2].to_string(index=False))  # 8-shot: leaked items or not
```

### The Re-Warm Bump

```{.python .input #continued-pretraining-rewarm-bump}
%%tab pytorch
def rewarm_bump(runs, within=40, tol=0.01):  #@save
    """Per arm: the bump, the largest rise of the general loss over the
    arm's own loss at step 0 in the first `within` steps (nats per token);
    the step of that peak; and how much of it the end has healed (peak
    minus final loss; negative if the loss ends above the peak). The peak
    is a transient only if the loss falls more than `tol` below it inside
    the window; otherwise (still rising, or a flat top: forgetting) the
    bump is NaN."""
    rows = []
    logs = runs.logs.dropna(subset=['general_loss'])
    for arm, g in logs[logs['arm'] != 'base'].groupby('arm', sort=False):
        loss = g.set_index('step')['general_loss'].sort_index()
        early = loss.loc[:within]
        if 0 not in loss.index or len(early) < 2:
            continue
        peak = early.iloc[1:].idxmax()
        rise = loss[peak] - early.loc[peak:].min() > tol  # falls again
        rows.append(dict(arm=arm, step=peak,
                         bump=loss[peak] - loss[0] if rise else math.nan,
                         healed=loss[peak] - loss.iloc[-1] if rise
                         else math.nan))
    return pd.DataFrame(rows, columns=['arm', 'bump', 'step', 'healed'])
```

```{.python .input #continued-pretraining-bump-table}
%%tab pytorch
bump = d2l.rewarm_bump(runs).merge(runs.table[['arm', 'peak_lr']], on='arm')
nats = lambda v, none: none if np.isnan(v) else f'{v:.3f}'
bump['bump'] = bump['bump'].map(lambda v: nats(v, 'no transient'))
bump['healed'] = bump['healed'].map(lambda v: nats(v, '–'))
cols = {'arm': 'arm', 'peak_lr': 'peak lr', 'bump': 'bump (nats)',
        'step': 'step of the peak', 'healed': 'healed by the end'}
print(bump[list(cols)].rename(columns=cols).to_string(
    index=False, formatters={'peak lr': '{:.0e}'.format}))
```

<!-- Placeholder (prose): claim 8, T2 half: each bump is measured from the arm's own loss at step 0 (the training model before its first update), so a start that differs from the base costs nothing here. The bump scales with the peak rate (A against C) and heals during the decay ("healed by the end" is the peak minus the final general loss); "no transient" marks an arm whose general loss does not fall more than 0.01 nats below its peak inside the first 40 steps (still rising or flat: forgetting, not a bump); a negative "healed" means the loss ends above the peak. Compare against the A/A′ spread; "no bump resolved" for arms inside it. -->

### Replay on the Frontier

```{.python .input #continued-pretraining-frontier}
%%tab pytorch
fg = d2l.forgetting_gain(runs.base_docs, runs.docs)
ci = lambda r, k: f'{r[k]:.3f} [{r[k + "_lo"]:.3f}, {r[k + "_hi"]:.3f}]'
w = max([3, *map(len, fg['arm'])])  # the T1 stand-in has longer names
print(f'{"arm":<{w}} {"gain [95% CI]":<23} forgetting [95% CI]')
for r in fg.to_dict('records'):
    print(f'{r["arm"]:<{w}} {ci(r, "gain"):<23} {ci(r, "forget")}')
seed = fg.set_index('arm').reindex(['A', 'A′'])
print(f'seed spread (A vs A′): gain {abs(seed.gain.diff().iloc[-1]):.3f}, '
      f'forgetting {abs(seed.forget.diff().iloc[-1]):.3f}')
pct = lambda e: f'{e.value:.0%} [{e.lo:.0%}, {e.hi:.0%}]'
kept, forgot = d2l.replay_fractions(fg, 'B', of='A')
print(kept.note or f"B: {pct(kept)} of A's gain, {pct(forgot)} of A's "
      'forgetting')
d2l.plot_tradeoff(fg, chord=('C', 'A'))
```

<!-- Placeholder (prose): claim 5: B's forgetting as a fraction of A's and B's gain as a fraction of A's, as printed with their intervals (paired: the same document resamples); "most" only if the forgetting fraction's interval lies under 50%, "small cost" only if the kept-gain interval lies over 75%; else the measured fractions. The plot: the dashed line from the base through C to A is the no-replay lower bound the next cell tests B against. Under the T1 fallback there is no arm C: the cell says so. -->

<!-- Placeholder (prose): claim 6, the test (investigation of 2026-11-25: the line from the base through C, extended past C, lies above a concave frontier, so it tested nothing). Without replay the arms trace a frontier through the base that is concave (quadratic model: slope 1/sqrt(F) - 1), so the chord between two no-replay points lies on or under it: B, whose forgetting falls between C's and A's, is measured against the chord from C to A at its own forgetting. Pre-registered out-of-range cases: if B forgets less than C, the reference is the segment from the base to C (also a lower bound there); if B forgets more than A, nothing measured bounds the frontier and the cell says so, no verdict. If B does not forget at all (point estimate at or below 0), the segment's extension below 0 bounds the frontier from above, not below: no verdict either (F21 review finding 5). Wording (F21 review finding 4: the chord is a lower bound, so only "below" places B relative to the frontier itself): "above the measured no-replay frontier (the C → A chord)", or "beats every interpolation of the no-replay runs", only if the interval excludes 0 and the excess exceeds the A/A′ spread, never "above the no-replay frontier" plain; "on the chord within the seed spread" otherwise; "below the chord" if the interval lies under 0, and then the reading is "a no-replay run between C and A does at least as well" (not "C is the better trade-off": the run that beats B is the no-replay run at B's forgetting); never "above the line". The second line gives the seed spread and the excess against the chord to A′ instead (when B forgets less than C, both references are the base → C segment, and the line says there is no A′ chord). -->

```{.python .input #continued-pretraining-frontier-chord}
%%tab pytorch
ex = d2l.frontier_excess(fg, 'B', chord=('C', 'A'))
print(ex.note or f'B − no-replay reference ({ex.ref}): {ex.value:+.3f} '
      f'[{ex.lo:+.3f}, {ex.hi:+.3f}] nats/token')
alt = d2l.frontier_excess(fg, 'B', chord=('C', 'A′'))
chord = (f'B − {alt.ref}: {alt.value:+.3f}' if 'chord' in alt.ref else
         'C → A′ chord:' if alt.note else
         'C → A′ chord: none, B forgets less than C')
print(f'seed spread (A vs A′): gain {abs(seed.gain.diff().iloc[-1]):.3f}; '
      + chord)
if alt.note:
    print(f'  {alt.note}')
```

### Equal-Token Accounting

<!-- Placeholder (prose): replay tokens are not domain tokens: B saw 25% fewer domain tokens than A in the same 80M. A and A′ were evaluated on the full sets at step 229, where they had seen as many domain tokens as B in its whole run; compare B there, never interpolated from the 15-step grid. -->

```{.python .input #continued-pretraining-equal-tokens}
%%tab pytorch
eq = runs.equal.set_index('arm').reindex(['A', 'A′'])
B = runs.table.set_index('arm').reindex(['B']).iloc[0]
m = eq['domain_tokens'].iloc[0] / 1e6
d, g = eq['domain_loss'].to_numpy(), eq['general_loss'].to_numpy()
print(f'domain loss at {m:.3g}M domain tokens: A {d[0]:.3f} '
      f'(A′ {d[1]:.3f}), B {B.domain_loss:.3f}')
print(f'general loss at the same point: A {g[0]:.3f} (A′ {g[1]:.3f}), '
      f'B {B.general_loss:.3f}')
lr = runs.logs.set_index(['arm', 'step'])['lr'] / B.peak_lr
print(f'learning rate there, share of the peak: A '
      f'{lr.get(("A", eq["step"].iloc[0]), math.nan):.0%}, '
      f'B {lr.get(("B", B.steps), math.nan):.0%}')
```

<!-- Placeholder (prose): claim 7: read the two pairs against the A/A′ spread: at equal domain tokens, what replay costs in domain loss and what it buys in general loss. State the confound the third line prints: A at the equal-token step is still at about a quarter of its peak rate, while B has decayed to 10%, so A still carries part of the noise-ball excess that B has shed; this favours B by an amount comparable to the effect (a few hundredths of a nat). Draw no conclusion from a difference of that size. -->

### The Suite

```{.python .input #continued-pretraining-suite-deltas}
%%tab pytorch
last = runs.items.groupby('arm')['step'].transform('max')
wide = runs.items[runs.items['step'] == last].pivot_table(
    index=['task', 'item_id'], columns='arm', values='score')
tasks = wide.index.get_level_values('task')
w = 1 / tasks.map(tasks.value_counts()).to_numpy()
w = w / w.mean()  # every task weighs the same in the suite mean
print(f'{"arm":<4} {"Δ suite mean (points)":>22}  95% CI')
for arm in [a for a in ('A', 'B', 'C') if a in wide]:
    r = d2l.paired_bootstrap(wide[arm] * w, wide['base'] * w)
    print(f'{arm:<4} {100 * r.mean:>+22.1f}  [{100 * r.ci[0]:+.1f}, '
          f'{100 * r.ci[1]:+.1f}]')
```

<!-- Placeholder (prose): claim 9: which suite changes are resolved (CI excludes 0); "not resolved" otherwise. The suite measures general ability, and its items are not the domain. -->

### The Branch Point at T1

<!-- Placeholder (prose): the same machinery on the reference model (sec_lm_reference_model) at T1: 12M tokens per arm at T = 1,024 from the hosted R2-tokenized slices: the same reasoning traces as plain text (User: … Assistant: …, no chat tokens; same question split) and FineWeb-Edu. Arm A under three data seeds (the spread that decides "not resolved"), B with 25% replay, the cold restart (the final checkpoint at the base run's own peak 6e-4, no warmup, fresh moments: the pitfall), the branch from the plateau state at step 5,100 (lm-r2-s5100-state: weights and AdamW moments restored, the rate continuing at 6e-4 and decaying linearly to zero), and cold-plateau, the branch with fresh moments (same weights, rate and schedule; fix pass, so that the two differ only in the moments). This is also the configuration every claim of the T2 arms falls back to while they are pending. -->

```{.python .input #continued-pretraining-t1-arms}
%%tab pytorch
ARMS_T1 = {'A': dict(peak_lr=3e-4, replay=0.0, data_seed=0),
           'A′': dict(peak_lr=3e-4, replay=0.0, data_seed=1),
           'A″': dict(peak_lr=3e-4, replay=0.0, data_seed=2),
           'B': dict(peak_lr=3e-4, replay=0.25, data_seed=0),
           # peak_lr None: the base run's own peak (6e-4)
           'cold': dict(peak_lr=None, replay=0.0, data_seed=0, warmup=0),
           'cold-plateau': dict(peak_lr=None, replay=0.0, data_seed=0,
                                warmup=0, start='plateau',
                                schedule='linear', moments='fresh'),
           'branch': dict(peak_lr=None, replay=0.0, data_seed=0, warmup=0,
                          start='plateau', schedule='linear')}
t1 = d2l.cpt_arms(ARMS_T1, base='r2', tokens=12_000_000, seq_len=1024,
                  batch_tokens=65_536)
table = t1.table.merge(d2l.rewarm_bump(t1)[['arm', 'bump']], on='arm',
                       how='left')
cols = dict(arm='arm', bump='bump', domain_loss='trace',
            general_loss='general', book_loss='book')
print(table[list(cols)].rename(columns=cols).to_string(
    index=False, na_rep='–', float_format='{:.3f}'.format))
gaps = d2l.early_gaps(t1, [('cold-plateau', 'branch'), ('cold', 'A')],
                      seeds=['A', 'A′', 'A″'])
print('largest general-loss gap over steps 1-40 (nats/token)')
print(gaps.to_string(index=False, float_format='{:.3f}'.format))
```

<!-- Placeholder (prose): the table's units (nats per token; "–" is an arm with no transient bump, or the base). Claims 8b and 8c are read from the second table (F21 review finding 3: on traces the arms' general loss may still rise at step 40, so the bump is "–" and a bump difference undefined; the gaps are defined either way). Claim 8c (fix pass: run B compared the branch with A at another rate, which tested nothing): branch and cold-plateau start from the same plateau weights with the same data order, rate and schedule and differ only in the AdamW moments, restored against fresh, so forgetting cancels in their paired curves; the statistic is the largest gap cold-plateau − branch in general loss over steps 1-40, against the yardstick, the largest gap between A's three seeds over the same steps ("the restored moments removed / reduced the early rise by x" if the gap exceeds the yardstick; "no difference resolved" otherwise). Mechanism for the prose: the s5100 moments were estimated at 128 x 4,096 = 524K tokens per step, the branch steps at 64 x 1,024 = 65K, so its gradient noise is larger than the restored second moments expect and it takes larger steps until v adapts (beta2 = 0.95, about 20 steps); run B's branch bump of 0.195 fits that. Claim 8b: the cold restart (final checkpoint, fresh moments, the base run's peak 6e-4 with no warmup) against A at matched steps, the largest gap cold − A over steps 1-40 against the same yardstick ("no spike resolved" if inside it; the gap includes cold's doubled peak rate, so a resolved gap reads "the cold restart's general loss rose faster", and "spike" only if cold's bump is a transient in the first table). Branching from a plateau is the cheap way to continue a run that one controls; a released model ships no moments, which is the Qwen case. -->

## Mid-Training Stages and the SmolLM3 Trajectory

<!-- Placeholder (prose): production runs continue pretraining in stages before post-training. "Mid-training" names two operations (proposal §3): a late stage on a better mixture that still holds general text (the rate decays; Llama 3's annealing, OLMo 2's stage 2, Qwen3's S2, Olmo 3's stage 2, SmolLM3's stage 3), and a change of format and task before supervised fine-tuning (SmolLM3's reasoning stage: 35B tokens of OpenThoughts3-1.2M and Llama-Nemotron traces, four epochs, about 140B tokens, ChatML with wrapped packing, no general text; the authors call the result "a pure reasoning model" and evaluate it only with the chat template, at temperature 0.6 with a 32,768-token budget). The definition that serves the reader is the operation this section taught: continue next-token training from a trained checkpoint on a shifted mixture with a re-set schedule; the stage table carries the two properties that decide what a stage costs. DeepSeek-V3 has no such stage (pretraining, two context-extension phases of 1,000 steps, reasoning distilled from R1 in post-training): one clause, no row. SmolLM3-3B publishes a checkpoint at the end of every stage (HuggingFaceTB/SmolLM3-3B-checkpoints), its stage configurations (smollm3-configs) and its training logs; token counts come from the configuration files (2,359,296 tokens per step) and the blog. The post-training branches (it-SFT, it-soup-APO, it-LC-expert) are the stages that follow; this cell scores the base-model branches. The section's own arms are the causal evidence for what replay does; the table links SmolLM3 to them without claiming that replay would have prevented SmolLM3's loss. -->

<!-- Table (prose): tab_lm_cpt_stages, a markdown table with columns stage / tokens / general text in the mixture / chat special tokens, every entry cited (S/investigate/smollm3/proposal.md §3, sources §10): Llama 3 annealing experiments, 8B (40B; 70% default mix; no; Llama 3 paper §3.1.3, §3.4); OLMo 2 stage 2 (50B-300B per run; mostly high-quality web; no; OLMo 2 paper §2.3); Qwen3 S2 (about 5T; not published; not published; Qwen3 report §3.2); Olmo 3 stage 2 (100B; 27.5% web + 5% PDFs; no: tested and removed, GSM8K 49.43 → 0 with chat tokens in the data; Olmo 3 paper Table 5, §3.5.4); SmolLM3 stage 3 (about 1.1T; 63% web; not stated; SmolLM3 blog); SmolLM3 reasoning stage (140B = 4 × 35B; none; yes: ChatML; SmolLM3 blog). Not claimed: that the stage's cost is the price of reasoning in general (Olmo 3 Table 10: 8% thinking traces in a mixture with a third general text raise the base average 48.8 → 50.7; cite as the published counterexample). -->

```{.python .input #continued-pretraining-smollm3}
%%tab pytorch
SMOLLM3_STAGES = ('stage1', 'stage2', 'stage3', 'lc32k', 'lc64k', 'mid')
traj = d2l.smollm3_trajectory(SMOLLM3_STAGES)
pct = lambda v: f'{100 * v:.0f}'
cols = {'cloze': lambda v: f'{100 * v:.1f}',
        **dict.fromkeys(['8-shot', '4-shot', 'chat', 'forced', 'cut'], pct),
        **dict.fromkeys(['web', 'science', 'book', 'traces'], '{:.3f}'.format)}
if len(traj.table):  # nothing but the label while the result is pending
    print(traj.table.to_string(index=False, formatters=cols))
    math500 = d2l.answer_table(traj, 'math500')  # the gate's harder rung
    if len(math500):
        head = f'MATH-500 (n = {math500["n"].max()})'
        print(math500.drop(columns='n').rename(  # Minerva prompt: 4 shots
            columns={'checkpoint': head, '8-shot': '4-shot'})
              .to_string(index=False, formatters=cols))
    d2l.plot_smollm3(traj)
```

<!-- Placeholder (prose): read the table and the plot. Four instruments per checkpoint: the cloze suite (its mean over six tasks; per-task scores only as the plot's thin lines), GSM8K in two formats (8-shot completion, the base-model format, 256 new tokens; one ChatML user turn with thinking, the reasoning stage's own format, 4,096 new tokens, greedy, the answer after </think>; "cut" is the share of chat replies stopped at the budget, which count as no answer, as in chapter 18; "forced" is the chat accuracy with budget forcing, as in the Qwen arms' GSM8K cell: a cut reply's think block is closed and the model writes its number, so every item has an answer; a cut reply scores 0 in "chat", so chat / (1 − cut) is the accuracy of the replies that were not cut), and bits per byte on web, science and held-out book text and on reasoning traces. "traces" are 500 held-out OpenThoughts3 conversations, whose dataset SmolLM3's reasoning stage trained on four times: the column is "traces (seen)", an upper bound on the gain in fit; the capability reading rests on GSM8K, a test set. Bits per byte now put no token before a document (SmolLM3 trained with document masks and no BOS, so the first token, which has no context, goes unscored with its bytes); the previous version's <|begin_of_text|> inflated mid-training's book number by about 5% (investigation report §3). One prompt per format for all six checkpoints: the mid-training tokenizer's chat template is plain ChatML and the base checkpoints ship none; LC 64K already answers a ChatML user turn with a complete <think> block (pilot), so the chat format is not foreign to the base checkpoints. The token counts are reconstructions from the stage configurations (smollm3-configs: 2,359,296 tokens per step; the stage-end steps) and the SmolLM3 blog (stages end at 8T, 10T and 11.1T; two long-context stages of about 50B tokens each; mid-training 140B): cite both, and quote them as the blog rounds them. Units: cloze, 8-shot, chat, forced and cut are percentages (cloze to 0.1, the others whole points: 500 items give a 95% half-width of about 4 points), bits per byte to 0.001. Accuracies to the nearest 5 points for GSM8K. The harder rung did not run: a pre-registered gate on the first 100 items (MATH-500 only if either chat accuracy were above 85% or the two within 5 points) found neither condition on the chat column; on the gate's items that column was limited by the 4,096-token budget for mid-training (its replies were cut far more often than LC 64K's, and almost every reply that was not cut was right), so the gate's outcome is a budget effect, not GSM8K separating the two checkpoints. One clause, no gate numbers and no MATH-500 numbers (the page's own 500-item columns carry the budget reading, claim 10e). Author ruling 2026-11-28 (option c, then shared with claim 13, whose Qwen arms moved to 16,384 tokens and sampled chat replies on 2026-11-29; SmolLM3 unchanged): the budget stays at 4,096 and the chat column is read, so the rung stays out. The GSM-Symbolic check did not run: its pre-registered rule needs a mid − LC 64K chat gain whose interval excludes 0, and the 500 items give a drop (claim 10e); no contamination line. The next cell gives the changes between adjacent checkpoints with intervals. -->

<!-- WRITER: since the author ruling of 2026-12-09 SmolLM3's chat format is sampled with the Qwen arms' settings (temperature 0.6, top-p 0.95, top-k 20, one reply per item from its own seed), not greedy; the 8-shot format stays greedy, budgets unchanged. The placeholder's "4,096 new tokens, greedy", "SmolLM3 unchanged" and the gate's numbers (greedy) predate the regeneration; the 8-shot format also stops at chat markers now. -->

<!-- WRITER: MATH-500 rung now runs (run 4: sampled chat replies; the rule fired: first 100 items LC 64K 73%, mid 70%, neither above 85% but within 5 points). The placeholder's "The harder rung did not run ... so the rung stays out" and "no MATH-500 numbers" are superseded: the cell now prints a second block, MATH-500's numeric subset (n = 376) for stage 3, LC 64K and mid-training (columns 4-shot, chat, forced, cut; the Minerva 4-shot completion greedy, 1,024 new tokens; the chat turn sampled as GSM8K's, 8,192 new tokens, cut = share stopped there), and the plot adds two point series (MATH-500 8-shot and chat). Stage 3 is the rung's anchor before the long-context stages. Stage 3 almost never closes its think block in chat (on GSM8K 493 of 500 sampled chat replies were cut or left the block open; chat accuracy about 0), so S3 → LC 64K is read from the 8-shot and forced columns only, never from chat. Say once that the gate's rule fired on the sampled replies and not on the earlier greedy ones (84% and 63%); quote MATH-500 to whole points (376 items: 95% half-width about 5 points). -->

```{.python .input #continued-pretraining-stage-deltas}
%%tab pytorch
deltas = d2l.stage_deltas(traj)
ci = lambda r, k, d: (f'{r[k]:+.{d}f} [{r[k + "_lo"]:+.{d}f}, '
                     f'{r[k + "_hi"]:+.{d}f}]')
star = lambda r, k: f'{r[k]:+.1f}' + ('*' if r[k + '_lo'] > 0
                                      or r[k + '_hi'] < 0 else '')
row = lambda name, cells, ws: f'{name:<14}' + ''.join(
    f'{c:<{w}}' for c, w in zip(cells, ws)).rstrip()
gsm = ('gsm8k_completion', 'gsm8k_chat', 'gsm8k_forced')
ws = (21, 15, 15, 15)  # cloze to 0.1 points, GSM8K whole points
print(row('Δ points', ['cloze [95% CI]', 'GSM8K 8-shot', 'GSM8K chat',
                       'chat, forced'], ws))
for r in deltas.to_dict('records'):
    print(row(r['transition'], [ci(r, 'cloze', 1)]
              + [ci(r, k, 0) for k in gsm], ws))
math_deltas = d2l.answer_deltas(traj, 'math500')  # S3 → LC64K, LC64K → mid
if len(math_deltas):
    print(row('Δ points', ['', 'MATH 4-shot', 'MATH chat', 'chat, forced'],
              ws))
    for r in math_deltas.to_dict('records'):
        print(row(r['transition'], [''] + [ci(r, k, 0) for k in (
            'completion', 'chat', 'forced')], ws))
domains = ('web', 'science', 'book', 'traces')
print(row('Δ BPB, %', domains, (10,) * 4) + '  * 95% CI excludes 0')
for r in deltas.to_dict('records'):
    print(row(r['transition'], [star(r, d) for d in domains], (10,) * 4))
```

<!-- Placeholder (prose): claims 10a-10f, what each stage moves. Quote only changes whose interval excludes 0 (points: items paired, every cloze task weighing the same; bits per byte: relative change, documents paired; the starred entries); the rest "unchanged within the interval". 10a: stage 3 (decay, 63% web) raises the cloze mean and lowers bits per byte on web, science and book. 10b: the long-context stages leave short-context scores unchanged within the interval (quote the exceptions as they are). 10c: the reasoning stage lowers the cloze mean (quote the mean with its interval; "every task falls" from the plot's thin lines, with the per-task paired changes of d2l.cloze_task_deltas, which the claims step reads from the artifact) and raises bits per byte by about 30% on web and science and about 75% on book text (quote "about"). 10d: the reasoning stage lowers bits per byte on traces (seen); if it does not, that is a scoring fault to find before writing. 10e, 10f: GSM8K chat and 8-shot, mid-training against LC 64K, two-sided and open; the readings of the 2 × 2 (proposal §5): chat up with completion unchanged or up = reasoning that survives a change of format, paid for in general-text fit; chat up with completion down = a gain tied to the format; no gain in either format = state the two measured facts (the cost on general text, the better fit to traces) and cite the authors' own evaluation (extended thinking on AIME 2025, LiveCodeBench, GPQA for the released model), never "the stage improved reasoning". Read 10e from the page's 500 items only, never from the gate's 100: the table's chat, forced and cut columns (accuracy of the replies not cut = chat / (1 − cut)) and the next cell's "GSM8K chat" and "chat, forced" changes with their intervals. Mid-training's chat replies run long, so say what the budget does (the share cut, the accuracy when not cut, the forced change against the scored one), and give the verdict on the chat column (author ruling 2026-11-28, option c, for SmolLM3 still: 4,096 tokens, greedy, the chat column read as including thinking length; the forced change is reported beside it). Earlier stages: stage 2 raises the math share from 3% to 10% and stage 3 to 13%; say whether 8-shot GSM8K registers it. Contamination: the GSM-Symbolic check did not run (no chat gain), so nothing to report. -->

<!-- WRITER: MATH-500 rung now runs (run 4: sampled chat replies; the rule fired: first 100 items LC 64K 73%, mid 70%). The cell prints a MATH-500 block after the GSM8K rows (its own header line "MATH 4-shot / MATH chat / chat, forced"; rows S3 → LC64K and LC64K → mid, items paired, 95% intervals), so claim 10h returns: S3 → LC64K says whether the long-context stages move the harder task (as 10b for the short-context scores), LC64K → mid what the reasoning stage does to it; the 2 × 2's "no chat difference on GSM8K but a gain on the harder task = depth on hard problems only" reading applies again. S3 → LC 64K is read from the 8-shot and forced columns only: stage 3 almost never closes its think block in chat, so its chat column measures the format, not math. The footnote "* the 95% interval excludes 0 (documents paired; points: items)" is now "* 95% CI excludes 0" at the end of the "Δ BPB, %" header line (the cell keeps to 15 lines); the pairing (documents for bits per byte, items for points) is stated in the prose. Quote only changes whose interval excludes 0. -->

<!-- Placeholder (prose): calibration as the mechanism. Restate temperature in one sentence (the logits divided by T before the softmax). A model is calibrated on a text when its entropy equals its loss and its best temperature is 1. The table: for LC 64K and mid-training on web, book and traces, the loss (nats per token), the mean entropy, the top-1 accuracy, the temperature on the grid {0.8, 1, 1.25, 1.5, 2} with the lowest loss, the loss there, and "recovered", the share of the loss's rise over the previous checkpoint that the best temperature takes back. -->

```{.python .input #continued-pretraining-smollm3-calibration}
%%tab pytorch
calib = d2l.smollm3_calibration(traj)
show = calib[calib['checkpoint'].isin(['LC 64K', 'mid-training'])
             & calib['domain'].isin(['web', 'book', 'traces'])]
three = '{:.3f}'.format
if len(show):  # empty while the trajectory is pending
    print(show.to_string(index=False, na_rep='–', formatters={
        'loss': three, 'entropy': three, 'top-1': three,
        'best T': '{:g}'.format, 'loss at best T': three,
        'recovered': lambda v: f'{100 * v:.0f}%'}))
    d2l.plot_smollm3_calibration(calib)
```

<!-- Placeholder (prose): claim 10g. Base checkpoints are calibrated on general text: entropy about equal to loss, best temperature 1 (quote LC 64K's rows; the plot shows all five base checkpoints on the diagonal). After the reasoning stage the model is overconfident on general text: entropy well below the loss (0.7-1.4 nats in the investigation), best temperature 1.25-1.5, which recovers about a third of the rise; the rest is lost ranking (top-1 accuracy lower), which no temperature repairs. On the traces (seen) the prediction is a low loss with entropy matching it: the model learned the confidence that is right for the text it trained on, far more predictable than web text, and carries it to text where it is wrong. If mid-training is overconfident on the traces too, the cause stated is repetition (four epochs), not the domain. The traces are seen documents: "calibrated on its training text", not "on new traces". The diagnostic transfers to any fine-tuned model: entropy against loss and the best temperature tell a confidence problem that one scalar repairs from a loss of knowledge. -->

<!-- Placeholder (prose): two checkpoints re-scored live: LC 64K and mid-training on the first 32 of the 500 GSM8K items in both formats (greedy, the committed budgets and batch sizes, no forced answers), against the committed accuracies, on the same 32 items and on all 500. Why 32 in one batch (the cell's comment): greedy decoding in bf16 is not batch-invariant, because the kernels' reduction order depends on the batch shape, and over thousands of generated tokens one changed argmax changes the rest of the reply. The committed run batched 32 replies, so the live cell batches the same 32: on the same GPU type it reproduces them token for token (measured on mid-training: 32 of 32 replies equal), whereas 25 items in a batch of 25 changed every reply and 7 of the 25 chat scores (16 correct to 11). One chat batch takes about 5 minutes (mid-training's replies often run to the 4,096-token budget), so two batches per checkpoint would take the normal run past 15 minutes. With 32 items the live interval (Wilson, 95%) is wide, up to about ±16 points, so the 500-item check almost cannot fail; the same-items column is the reproduction check. -->

<!-- WRITER: the live cell now uses the committed decoding (chat sampled with each item's seed, 8-shot greedy), not "greedy". The batch argument still holds: a seed fixes an item's random numbers, but bf16 logits depend on the batch, so one flipped near-tie changes the rest of the reply; the 32-of-32 and 25-item measurements were made with greedy decoding. -->

```{.python .input #continued-pretraining-smollm3-live}
%%tab pytorch
# 32 items in one batch, as the committed run batched them (bf16 decoding
# depends on the batch); two batches would take over 15 minutes
live = d2l.smollm3_gsm8k(['lc64k', 'mid'], n=32)
gsm = traj.answers[traj.answers['task'] == 'gsm8k']
mean = lambda d: d.groupby(['checkpoint', 'format'])['score'].mean()
same = mean(gsm[gsm['item_id'].isin(set(live['item_id']))])
committed, n = mean(gsm), live['item_id'].nunique()
pc = lambda v: '–' if math.isnan(v) else f'{100 * v:.0f}%'  # – : pending
print(f'{"checkpoint":<14}{"format":<8}{f"live (n = {n}) [95% CI]":<24}'
      f'{"committed: same items":<23}all items')
for (name, fmt), g in live.groupby(['checkpoint', 'format'], sort=False):
    lo, hi = d2l.wilson_ci(g['score'].sum(), len(g))
    now = f'{100 * g["score"].mean():.0f}% [{100 * lo:.0f}, {100 * hi:.0f}]'
    then = [pc(c.get((name, fmt), math.nan)) for c in (same, committed)]
    label = {'completion': '8-shot'}.get(fmt, fmt)
    print(f'{name:<14}{label:<8}{now:<24}{then[0]:<23}{then[1]}')
```

<!-- Placeholder (prose): claim 11: the live score equals the committed score on the same 32 items exactly (the same batch on the same GPU type; on another GPU the replies may differ, which is the batch-invariance point above), and each 500-item value lies inside its live interval (else report the difference and its cause). Hand-off: the long-context stages are what sec_lm_long_context trains; SmolLM3's authors report that the reasoning stage cost long-context recall on RULER and merged the released model 0.9/0.1 with a mid-training checkpoint to recover it (one sentence, cited). -->

## Summary

<!-- Placeholder (prose): summary bullets. -->

## Exercises

<!-- Placeholder (prose): 5-7 exercises per spec H: derive the frontier's concavity; the warmup excess in the noise-ball model (O(eta^2) against O(eta)); the cold-moment spike with no warmup (with the cold arm of the T1 cell); measure forgetting against replay share {0, 0.1, 0.25, 0.5} at T1 (about 15 minutes, four runs); measure the bump against the peak rate at T1; open: a mid-training mixture for long context, the bridge to sec_lm_long_context. -->
