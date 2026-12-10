# Continued Pretraining and Mid-Training
:label:`sec_lm_continued_pretraining`

We have treated the last checkpoint of a run as a finished model. The run
of :numref:`sec_lm_reference_model` stopped after 6,000 steps with its
learning rate at zero, and :numref:`sec_lm_low_precision` changed the
arithmetic of such a run without touching its shape. A released model is
seldom the end of its own training. The people who trained a base model
on web text want it to be better at mathematics, or to read a language of
which the web holds little, or to work through a problem before it
answers. Nobody trains for another month from nothing to get there. One
loads the checkpoint and trains on, with the same loss and the same loop,
on a different stream of text. This is *continued pretraining*, a
practice that already helped encoders on the tasks of a new domain
:cite:`Gururangan.Marasovic.Swayamdipta.ea.2020`.

The worry that comes with it is as old as training networks by gradient
descent. In 1989 McCloskey and Cohen taught a small network the sums with
one, from 1 + 1 to 9 + 1, and then the sums with two. After a few passes
over the twos the network had lost most of the ones
:cite:`McCloskey.Cohen.1989`. A language model with six hundred million
weights is not that network, but its situation is the same: the gradient
of the new text has no term that remembers the old. What does a new
domain cost in what the model knew, and what can be done about it?

Two decisions are ours. The first is the learning rate. A finished model
sits where a rate of zero left it, and its optimizer state is gone, so
the schedule has to start again. The second is the data, and here lies
the idea of this section. How much a model forgets depends less on how
far it moves than on the directions in which it moves, and a share of old
text in the new stream, called *replay*, is what tells the optimizer
which directions are costly. We work this out for a model with two
weights and test it on four continued runs of a released model. Then we
look at the same operation at full size, in the stages of a production
recipe whose intermediate checkpoints are public. Training on
instructions and on rewards, which follows such stages, is the subject of
:numref:`chap_lm_finetuning`. Here the loss is next-token prediction on
whole documents throughout.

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

Let us see the effect once before we study it. The base model is
Qwen3-0.6B-Base, which :numref:`sec_lm_hf_models` loaded and
:numref:`sec_lm_eval_suites` evaluated. The new domain is *reasoning
traces*. A trace is a question followed by the long think-aloud solution
of a larger model, written as a conversation between chat markers, the
strings `<|im_start|>` and `<|im_end|>` that open and close each turn
(:numref:`subsec_lm_templates`). The cell reads an early evaluation of
one of this section's runs, 15 steps and 3.9 million tokens after its
start. It prints the loss on traces that the run has not trained on, the
loss on general web text, and the mean accuracy on a suite of six
multiple-choice tasks like that of :numref:`sec_lm_reference_model`. The
output calls the run arm A. As in that section, an arm is one of the runs
that an experiment compares.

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

Fifteen steps were enough. The model was pretrained on tens of trillions
of tokens :cite:`Yang.Li.Yang.ea.2025`, and about one ten-millionth of
that amount lowered its loss on traces by 0.17 nats per token and raised
its loss on web text by 0.14. The six tasks did not notice. These are the
three observations that will run through the section: the new domain is
learned quickly, the loss on old text rises at once, and a suite of
multiple-choice tasks is too coarse an instrument to see the damage.

## Re-Warming a Finished Model

In what state does a finished model reach us? Its weights are where the
last step left them. Its learning rate had decayed to zero, or close to
it. And the two running averages of AdamW, the moments from which every
step is computed (:numref:`sec_adamw`), are not part of a release: the
files of Qwen3 hold weights and no optimizer state. A continued run
therefore begins with an optimizer that knows nothing and a learning rate
that has to come up from zero. Each of the two has a consequence for the
loss on the old data, and neither has anything to do with the new domain.

The first is the cold optimizer. At its first step Adam divides a single
gradient by its own magnitude, so that every weight moves by the full
learning rate in the direction that one batch suggests
(:numref:`subsec_scheduler-warmup`). In the stable phase of the reference
run the typical move was less than a quarter of the rate
(:numref:`sec_lm_reference_model`). At the start of training a first step
of this size disturbs a random initialization, which has nothing to lose.
Here it disturbs a trained model. A few steps of warmup keep the first
moves small until the averages hold more than one batch.

The second is the rate itself. With a constant learning rate $\eta$ the
weights do not settle in a minimum. They fluctuate around it, and
:numref:`sec_sgd` showed that for SGD on a quadratic loss the fluctuation
raises the expected loss above the minimum $\ell^*$ by an amount
proportional to the rate,

$$\mathbb{E}[\ell] - \ell^* \approx \frac{\eta\,\textrm{tr}\,\boldsymbol{\Sigma}}{4b},$$

where $\boldsymbol{\Sigma}$ is the covariance of the gradients of single
examples and $b$ the batch size. The decay at the end of a run removes
this excess, and raising the rate again brings it back. The formula will
not give us numbers for AdamW on a transformer, but it makes a prediction
that we can test: early in a continued run the loss on the *old* data
rises, and it rises more at a higher peak rate. We call this rise the
*re-warm bump*.

Raising the rate and decaying it again is nevertheless what one does, and
published experience supports it. Re-warming first raises the loss on old
and new data alike and improves the result on the new data in the longer
run :cite:`Gupta.Therien.Ibrahim.ea.2023`. At a larger scale re-warming,
re-decaying and replay together matched training again from scratch on
all the data :cite:`Ibrahim.Therien.Gupta.ea.2024`. Our runs use 10 steps
of warmup and a cosine decay to a tenth of the peak.

There is one way around both consequences, and it has to be planned. A
run with a constant phase can save its full state there, weights and
moments, and a decay can be started from such a state at any later time
(:numref:`subsec_scheduler-branching`). The reference run saved one at
step 5,100. Continuing from it needs no re-warming, since the rate never
went down, and no cold start, since the moments are in the file. Whoever
continues a released model does not have this choice. We therefore take
the released model first and return to the saved state once its results
are in.

## Replay and the Forgetting Frontier

Suppose that the schedule is settled. The model still moves away from
where it was, toward weights that suit the new text, and the old loss
rises because of where it goes. To see what governs this rise we need two
numbers per run. The *gain* is the fall of the loss on the new domain,
and the *forgetting* is the rise of the loss on general text, both
against the base model. A run is a point in the plane of the two, and the
question is which points can be reached.

### A Quadratic Model

Real loss surfaces are difficult to reason about. Let us therefore start
from the simplest case that contains both losses and generalize
afterwards. The model has one weight $\theta$. The base model is at
$\theta = 0$, a minimum of the general loss, and the domain would like
the weight at $\theta = \Delta$:

$$\ell_{\textrm{g}}(\theta) = \tfrac{1}{2}\,h_{\textrm{g}}\,\theta^2, \qquad \ell_{\textrm{d}}(\theta) = \tfrac{1}{2}\,h_{\textrm{d}}\,(\theta - \Delta)^2.$$

The curvatures $h_{\textrm{g}}$ and $h_{\textrm{d}}$ say how steeply each
loss rises away from its minimum. Wherever training ends, it ends at some
fraction $s$ of the way, $\theta = s\Delta$. There the general loss has
risen by $\tfrac12 h_{\textrm{g}}\Delta^2 s^2$ and the domain loss has
fallen by $\tfrac12 h_{\textrm{d}}\Delta^2\,(1 - (1 - s)^2)$. We write
both as fractions of their values at $s = 1$, where the model has gone
all the way. The forgetting is then $\phi = s^2$ and the gain
$\gamma = 2s - s^2$, and eliminating $s$ leaves a relation in which
neither curvature appears, nor the distance:

$$
\gamma = 2\sqrt{\phi} - \phi.
$$
:eqlabel:`eq_lm_cpt_frontier`

For every level of forgetting this curve gives the largest gain that the
model allows, and we call such a curve a *frontier*. It rises steeply
from the origin and flattens. Its slope is $1/\sqrt{\phi} - 1$, infinite
at $\phi = 0$ and zero at $\phi = 1$. A model that moves a tenth of the
way has 19% of the gain for 1% of the forgetting, and one that moves half
the way has 75% for 25%. The reason is that the base model sits at a
minimum of the old loss, where that loss is flat, and far from a minimum
of the new one. The first steps away from a minimum are nearly free. It
is the last ones that are expensive.

How does a run choose its $s$? Replay with a share $r$ of general data
minimizes the mixture $(1 - r)\,\ell_{\textrm{d}} + r\,\ell_{\textrm{g}}$,
whose minimum lies at

$$s = \frac{(1 - r)\,h_{\textrm{d}}}{(1 - r)\,h_{\textrm{d}} + r\,h_{\textrm{g}}}.$$

The weight stops earlier the larger the share of replay and the steeper
the general loss is against that of the domain. Stopping early, or
training at a lower rate for the same number of steps, also ends at some
$s < 1$. With one weight there is a single road from $0$ to $\Delta$, and
every method picks a point of the same curve. Replay is then no better
than stopping early, which is a little disappointing. One dimension is
too few to show what replay is for.

Two are enough. For a weight vector $\boldsymbol{\theta}$ with Hessians
$\mathbf{H}_{\textrm{g}}$ and $\mathbf{H}_{\textrm{d}}$, the base at the
origin and the optimum of the domain at
$\boldsymbol{\theta}_{\textrm{d}}$, the minimum of the mixture is

$$\boldsymbol{\theta}_r = \bigl((1 - r)\,\mathbf{H}_{\textrm{d}} + r\,\mathbf{H}_{\textrm{g}}\bigr)^{-1} (1 - r)\,\mathbf{H}_{\textrm{d}}\,\boldsymbol{\theta}_{\textrm{d}},$$

an average of the two optima in which each is weighted by its share and
its curvature. Take $\mathbf{H}_{\textrm{g}} = \textrm{diag}(10, 0.1)$,
$\mathbf{H}_{\textrm{d}} = \mathbf{I}$ and
$\boldsymbol{\theta}_{\textrm{d}} = (1, 1)$. The general loss is a
hundred times steeper along the first weight than along the second, and
the domain asks for the same move in both. Since both matrices are
diagonal, each weight follows the formula for one weight with its own
curvature, and at $r = 0.25$ the first weight goes 23% of the way and the
second 97%. Training without replay knows nothing of
$\mathbf{H}_{\textrm{g}}$. Its gradient points straight at
$\boldsymbol{\theta}_{\textrm{d}}$, because $\mathbf{H}_{\textrm{d}}$ is
the identity here, and a run that stops early has moved both weights by
the same fraction.

The next cell checks :eqref:`eq_lm_cpt_frontier` numerically for
$h_{\textrm{g}} = 10$ and $h_{\textrm{d}} = 1$ and then follows both
roads in the example with two weights. For four levels of forgetting it
prints the gain that replay reaches and the gain of the straight road.
The forgetting is in the units of the general loss here, which would rise
by 5.05 at $\boldsymbol{\theta}_{\textrm{d}}$, and the gain is a fraction
of the largest possible, since $\ell_{\textrm{d}}(\mathbf{0}) = 1$.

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

The identity holds to rounding. In the table replay gains more at every
level: at a forgetting of 0.2 it reaches 0.66 of the possible gain, and
the straight road 0.36. At that level both roads have moved the first
weight about a fifth of the way, which is all that the forgetting allows.
Replay has moved the second weight almost all the way as well, at next to
no cost, while the straight road has moved it a fifth too. Replay does
not hold the model back. It tells the optimizer in which directions the
old loss is steep, and the model goes far in the others.

Nothing can do better. A point with as little forgetting as a minimum of
the mixture and with more gain would give the mixture a smaller value
than its minimum. The replay solutions are therefore the frontier of the
model with two weights, and the straight road lies below it.

How much of this should we believe of a transformer? The model assumes
two fixed bowls and a run that reaches the bottom of their mixture. Our
runs last 305 steps and reach no minimum, and nobody has measured the
curvatures of two losses in six hundred million dimensions. We take two
things
from it, and no numbers. One is a prediction: a run with replay should
lie above the curve that the runs without replay trace out as their
learning rate or their length varies. The other is the shape of that
curve. The straight road of the cell is concave like the curve for one
weight, and a concave curve lies on or above every chord between two of
its points. This will let us test the prediction with two runs without
replay.

### Replay as a Seeded Mixture

In the data, replay is a mixture of two streams
(:numref:`sec_lm_data_mixtures`): a share $r$ of the windows comes from
general text. The obvious implementation flips a biased coin for every
window, and it destroys a property that :numref:`sec_lm_data_path` took
pains to establish, namely that the batch of a step is a function of the
files, the seed and the step. After a million flips the position in each
stream depends on all of them, and a run that is interrupted must save
the generator and both positions, or it reads other data than it would
have read without the interruption. An exercise of that section asked
where to keep the positions. The class below gives one answer. At step
$t$ it draws the number of windows that each stream contributes from a
multinomial distribution, with a generator that is seeded by the seed of
the run and by $t$. The counts of a step can thus be computed without the
steps before it. The position of a stream at step $t$ is the sum of its
counts over the earlier steps, and the class keeps these sums in a table,
which it extends when it is asked for a later step. Each stream hands out
its windows in its own shuffled order, whatever the weights of the
mixture.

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

One function builds the stream.

```{.python .input #continued-pretraining-mix-streams}
%%tab pytorch
def mix_streams(streams, weights, global_batch, seed=0, rank=0,  #@save
                world=1):
    """A MixStream: global_batch windows per step from streams in the
    shares weights (rank's slice of each batch)."""
    return MixStream(streams, weights, global_batch, seed, rank, world)
```

The state of such a stream is its seed and its step, and the library adds
the two methods that save and restore them. Two properties need a test.
We mix two copies of the validation shard of the reference corpus, read
under different seeds, in the proportion 3 to 1 at 128 windows per step.
Over 10,000 steps the share of the second stream should be 0.25 to within
three standard errors of a binomial count, which is 0.0011 here. And a
second stream that is restored from the state of one stopped after 4,321
steps should produce the same next 100 batches.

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

Both hold. Drawing the counts at random realizes any weights without
rounding, at the cost of a share that fluctuates from batch to batch: a
quarter of 128 windows is 32, give or take about 5. Over a run the share
is the one we asked for, and a resumed run reads what it would have read.
One more consequence will matter below. Because a stream keeps its own
order, an arm with a quarter of replay reads the same trace windows as an
arm without replay, in the same order, and gets through three quarters as
many.

### Estimates of Gain and Forgetting

The two coordinates of a run are differences of losses. The gain is the
loss of the base on a held-out set of the domain minus that of the
continued model, and the forgetting is the loss of the continued model on
a general set minus that of the base. Each loss is a sum over tokens
divided by their number, and the tokens of one document are not
independent, so an interval has to resample whole documents, as the
clustered bootstrap of :numref:`subsec_lm_eval_clustered` does. The base
and all arms are scored on the same documents, and the function below
applies the same resamples to all of them, which makes every difference a
paired one.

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

Before the estimator meets real runs we try it on data whose answer we
know. We make up 400 documents per set, between 100 and 3,000 tokens long
and with losses around 2.5 nats per token. The arm is better by 0.05 nats
per token on the domain set, with some noise per document, and unchanged
on the general set.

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

The estimate is 0.047, and its interval from 0.042 to 0.053 contains the
0.05 that we planted.

## Continued Runs of Two Models

### Base Model and Data

The training loop of :numref:`sec_lm_reference_model` expects a model of
our own class, one that takes the document mask of
:numref:`sec_lm_data_path` with every batch. `PackedGPT.adopt` wraps the
weights of the released model in that class without copying them. A
wrapper of this kind is a place for silent errors, so the cell checks two
things on four validation sequences of 512 tokens. Without a mask the
wrapped model must return the logits of the original bit for bit. With a
mask that declares each sequence a single document, which sends the
computation through the masked attention kernel, the loss must agree to
within the rounding of bf16.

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

The logits are identical, and the two losses differ by less than a
thousandth of a nat.

Now the data. A document is one conversation: a question between the
markers of a user turn, then an assistant turn that opens a block with
`<think>`, reasons for hundreds or thousands of tokens, closes the block
with `</think>` and states its answer. Here is one of the shortest
documents of our training stream, with most of its working left out.

```text
<|im_start|>user
Alex has 4 new shirts. Joe has 3 more new shirts than Alex. If Ben has
eight more new shirts than Joe, how many new shirts does Ben have?<|im_end|>
<|im_start|>assistant
<think> Let's break this down step by step.

1. **Alex has 4 new shirts.**
[...]
</think>

$\boxed{15}$<|im_end|>
```

Every document of ours closes its think block, because a model trained on
traces that were cut off learns to write replies that never finish
thinking.

The training stream mixes two kinds of trace. About 60% of its tokens are
long traces from OpenThoughts3-1.2M :cite:`Guha.Marten.Keh.ea.2025`, a
public collection of 1.2 million long solutions, sixteen to each of about
75,000 questions, all written by the reasoning model QwQ-32B. We keep
complete traces of at most 8,192 tokens. The other 40% are short worked
solutions that we generated for this section. Qwen3-8B, a model of the
same family with 8 billion parameters, solved the training problems of
three collections: GSM8K :cite:`Cobbe.Kosaraju.Bavarian.ea.2021`, MATH
:cite:`Hendrycks.Burns.Kadavath.ea.2021` and AQuA-RAT
:cite:`Ling.Yogatama.Dyer.ea.2017`. A solution was kept only if its final
answer agreed with the reference, a filter that admits several correct
solutions of one problem :cite:`Yuan.Yuan.Li.ea.2023`. Each solution is
wrapped like a trace, with the working inside the think block and the
boxed answer after it, as in the example. Why two kinds? Small models do
not consistently benefit from the long reasoning of a strong teacher, and
a mixture of long and short chains serves them better
:cite:`Li.Yue.Xu.ea.2025`.

Anyone who builds training data from generated text has three questions
to answer. Who wrote the problems? For the short solutions people did, in
all three collections. The questions of OpenThoughts3 are of both kinds:
its authors took some from human sources and others from collections that
models had written. Which model wrote the solutions, and under which
licence? QwQ-32B wrote the long ones and Qwen3-8B the short ones, and the
table below lists the licences. And could a test set have slipped in?
This question needs a filter. A document that shares a run of thirteen
words with a test problem of GSM8K or of MATH-500, the two sets on which
we will examine the models, is dropped, and so is every trace whose
question occurs in the held-out set.

That set consists of 500 conversations of OpenThoughts3 whose questions
no training document asks. With sixteen solutions to every question in
the collection, holding out documents would not be enough, so the set is
held out by question. The losses below read the first two million tokens
of the 196 conversations in the table, and thus nearly all of them. The
conversations are long, about 11,000 tokens on average and up to about
15,000, where no training trace has more than 8,192. They are scored in
windows of 2,048 tokens, so most windows begin in the middle of a
solution. The trace loss of this section is for the most part the loss of
continuing a line of reasoning whose beginning is out of sight. The
general set is validation text of FineWeb-Edu
:cite:`Penedo.Kydlicek.BenAllal.ea.2024`, web pages from the same corpus
as the replay stream and from a different file of it. A third set is
neither old nor new domain: the held-out sections of this book
(:numref:`subsec_lm_book_corpus`), technical prose on which no arm
trains. The cell prints the five streams, with their sizes in tokens of
the Qwen3 tokenizer.

```{.python .input #continued-pretraining-data}
%%tab pytorch
data = d2l.cpt_data('t2')
print(data.table.rename(columns=dict(documents='docs')).to_string(
    index=False, formatters={'docs': '{:,}'.format,
                             'tokens': '{:,}'.format}))  # Qwen tokens
```

The traces amount to 84 million tokens in 75,545 documents, a little more
than one arm reads, so no arm sees a document twice. In the source column
CoT stands for chain of thought, the written-out working of the short
solutions. The licences in the last column are those of the sources:
Apache-2.0 for OpenThoughts3, for AQuA-RAT and for the model that wrote
the short solutions, MIT for GSM8K and MATH, ODC-By for FineWeb-Edu.

### The Arms

All four arms start from the same weights and train for 305 steps of
262,144 tokens, that is 128 windows of 2,048, which makes 80 million
tokens. They differ in two settings (:numref:`tab_lm_cpt_arms`). Arm A is
the plain continued run at a peak learning rate of $10^{-4}$. Arm B
replaces a quarter of its windows by replay. Arm C keeps the data of A
and lowers the rate tenfold, which is the simplest way to forget less
and, in the quadratic model, a run that stops early on the straight road.
Arm A′ repeats A with another order of the data. It measures nothing new
and is the most important of the four, because the difference between A
and A′ is the size below which no other difference means anything.

:The four continued runs of Qwen3-0.6B-Base. All other settings are shared.
:label:`tab_lm_cpt_arms`

| Arm | Peak learning rate | Replay share | Data order |
|---|---|---|---|
| A | $10^{-4}$ | 0 | seed 0 |
| B | $10^{-4}$ | 0.25 | seed 0 |
| C | $10^{-5}$ | 0 | seed 0 |
| A′ | $10^{-4}$ | 0 | seed 1 |

The shared recipe follows the reference run, without its z-loss: AdamW
with $\beta_1 = 0.9$, $\beta_2 = 0.95$ and weight decay 0.1, gradients
clipped at norm 1, products in bf16 with the weights kept in fp32, and
document masks. The schedule is the one announced above, 10 steps of
warmup and a cosine decay to a tenth of the peak, and the moments start
from zero. The losses on half a million tokens of each evaluation set are
recorded every 3 steps for the first 30 steps, where the bump should be,
and every 15 steps after that. At the end each arm is scored on two
million tokens of each set (the book is shorter and is read whole), on
the suite and on a test of arithmetic that we come to shortly. An arm
takes about two hours on one of our GPUs. The cell loads the stored
results, after checking that they were produced by the configuration it
states.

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

The table gives the final losses in nats per token, and the plot shows
how they came about. Without replay the loss on held-out traces falls
from 1.66 to 1.35, and the loss on web text rises from 2.65 to 2.86. (The
opening read the first half million tokens of the traces, on which the
base model stands at 1.63.) At a tenth of the rate the trace loss falls
to 1.40 and the web loss rises to 2.70. More rate gives more of both.
Arms A and A′ agree to within 0.002 in every loss, so these differences
are dozens of times the yardstick.

In the curves the trace loss does most of its falling within the first
ten million tokens. The web loss of arm A jumps in the first steps, comes
part of the way back, and then climbs for the rest of the run. With
replay it rises more slowly, turns around after about a quarter of the
run and ends close to that of arm C.

The book is the surprise of the table. No arm trained on it, and it is
neither web text nor reasoning, yet its loss rises in every arm: by 0.14
nats without replay, by 0.08 with it, and by 0.04 at the low rate.
Forgetting is thus not confined to the text on which we happen to measure
it. And replay protects best what it replays: on web pages arm B is left
with a fifth of arm A's rise, on the 46 sections of the book with more
than half.

### GSM8K in Two Formats

Before we test the prediction about replay, one question about the gain
cannot wait. A lower loss on held-out traces is not yet a skill. The
traces are solutions of problems, so the direct question is whether the
arms solve problems better, and for this we take a test set: 500 problems
of GSM8K, the grade-school word problems of
:numref:`subsec_lm_generative`, the same 500 for every model. We ask in
two formats, because the format of the traces is not the one in which a
base model is normally asked.

The *completion* format is the way to ask a base model. The prompt holds
eight worked examples, each a line `Q:` with a question and a line `A:`
with a short solution, then the new question, and the model continues
after the last `A:` (:numref:`subsec_lm_protocol_example`). Decoding is
greedy, with at most 256 new tokens. The *chat* format is that of the
traces: one user turn with the question and nothing else, after which the
model may think. Here a reply may take 16,384 new tokens, and it is
sampled, because greedy decoding of long reasoning falls into loops that
repeat a passage until the budget is spent. The sampler
(:numref:`sec_decoding`) runs at a temperature of 0.6 with top-p 0.95 and
top-k 20, the settings that the model card of Qwen3 recommends for
thinking, and with a seed per problem. The answer of a chat reply is the
boxed number after its `</think>`. A reply that reaches the budget, or
one that ends without closing its think block, has no answer and counts
as wrong.

Under this rule the chat score depends on the length of the thinking as
well as on its quality, so we add a second reading. For a reply without
an answer we close the think block ourselves, append the words "The final
answer is" and an open box, and let the model write a number. This is
*budget forcing* :cite:`Muennighoff.Yang.Shi.ea.2025`. With it every
problem has an answer, and the column `forced` reports the accuracy.

The completion format has a trap. A model that has trained on
chat-formatted documents may end a plain answer the way those documents
end. Our short solutions end with `</think>`, a boxed answer and the
end-of-turn marker `<|im_end|>`, and a model that has read tens of
thousands of them will sometimes finish its answer to the ninth question
with the same tail, and then write on. What happens next is decided by
the evaluation code. If generation stops only at the next `Q:`, the tail
is part of the reply. A scorer that takes the last number of the reply
may still find the right one. A scorer that expects the phrase "The
answer is" near the end may find nothing, and then the model scores zero
on problems that it has solved. The authors of Olmo 3 met the effect at
full strength. With chat markers in the data of a late pretraining stage
their base model wrote the markers at inference, and its GSM8K score fell
from 49 to 0, mostly because the answers could no longer be parsed. They
took the markers out of that data :cite:`OLMo3.2025`.

On the side of evaluation the remedy has three parts, and the standard
harnesses implement the first two.

1. Stop generation at the delimiter of the prompt, here the `Q:` that
   would open a tenth problem, at the end-of-document token, and at every
   chat marker that the model may have seen. The GSM8K tasks of
   lm-evaluation-harness stop at the delimiter, at the end-of-document
   token and at `<|im_end|>`
   :cite:`Biderman.Schoelkopf.Sutawika.ea.2024`, and OLMES, the
   evaluation standard of :numref:`sec_lm_scoring`, adds a blank line
   :cite:`Gu.Tafjord.Kuehl.ea.2025`. We add the start-of-turn marker
   `<|im_start|>` and the two think markers.
2. Score only the text before the stop.
3. Report how many replies ended at a chat marker. Before blaming a
   change of the score on them, check whether those replies are less
   accurate than the others.

The third part is there because the obvious inference can be wrong. In
runs of ours whose short solutions came from another source, between
about an eighth and a quarter of the arms' completion replies ended at a
chat marker, and yet the arms were not measurably less accurate on those
problems than on the others. The scorer read only the text before the
first marker, so the leak changed no score. Under another scorer it could
have cost everything, as it did for Olmo 3. A leak of chat markers is
therefore an issue to look for, and to report, whenever a model that has
seen chat-formatted text is asked with a plain prompt. What it costs is a
separate question, which the stops and the scorer decide.

The cell prints three tables. The first gives, per model, the accuracy in
the completion format (`8-shot`), in the chat format and with forced
answers. Its last three columns are the share of chat replies cut at the
budget, the share that never close their think block, and the share of
completion replies that ended at a chat marker. The second gives each
arm's change against the base in points, with a 95% interval from
resampling the problems in pairs (:numref:`subsec_lm_eval_paired`). The
third is the check of part 3: per arm the number of replies that ended at
a chat marker, which it calls leaked, and the change against the base on
those problems and on the others.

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

Take the chat columns first. The base model, asked a bare question in the
chat format, gets 12% and runs to the budget in 72% of its replies. Arms
A, B and A′ get 64 to 68%. They close their think block and stop, and 1%
of their replies are cut. This is a gain of more than 50 points from 80
million tokens, and the replay of arm B took nothing from it that 500
problems can show, since B lies between A and A′. Arm C gets 35%, and its
last columns say why. It never runs out of budget, but 27% of its replies
end inside the think block. A tenth of the rate was enough to learn much
of the reasoning and not enough to learn where it ends: with forced
answers arm C reaches 52%.

The completion format gives a more sober answer. The base model gets 60%,
and every arm is 2 to 4 points lower with an interval that contains zero,
which is no measurable change. The training has left its mark on this
format all the same. At the high rate and without replay, about one
8-shot reply in eight now thinks aloud in the manner of the long traces
until its 256 tokens are spent, against about one in thirty for the base
model. A reply that is cut is seldom right. The table has no column for
this share. The share means that the budget is part of the 8-shot score
as well.

What, then, did 80 million tokens teach this model? The arms answer a
chat question somewhat more often than the base model answered with eight
worked examples, 64 to 68% against 60%, under another decoder and with 64
times the budget. With eight examples their own accuracy has not
measurably moved. The tables hold no evidence that the model learned more
arithmetic. What they show it learned is a format in which to use what it
knew.

The third table has little to work on in these runs. Between 1 and 16 of
the 500 replies ended at a chat marker, too few for any estimate in two
arms and for a narrow one in the other two. On the remaining problems the
change is that of the whole set. The check is in place, and this time it
has nothing to find.

### The Re-Warm Bump

We predicted that the loss on old data rises in the first steps of a
continued run, and more at a higher rate. To read this from the logs we
need a definition that separates a bump from the forgetting that follows
it. We take the largest rise of the general loss over its value before
the first update, within the first 40 steps, and call it a bump only if
the loss comes down again by more than 0.01 nats inside those 40 steps. A
loss that just keeps rising has no bump. Its rise is forgetting.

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

The table adds each arm's peak rate and the step at which its bump peaks.
The column `healed by the end` is the general loss at that peak minus the
final general loss, which is negative for an arm that ends above its
bump.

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

The prediction holds in direction and fails in proportion. At a peak rate
of $10^{-4}$ the web loss rises by 0.17 and 0.19 nats in the two arms,
and at $10^{-5}$ by 0.05. Ten times the rate gives between three and four
times the bump, where the formula for SGD would give ten. A warmup too
short for the noise to build up does not rescue the formula, since it
then predicts a ratio above ten
(Exercise :exref:`ex_lm_continued_pretraining-warmup`).

The curves show what the formula leaves out, and it is more than a
factor. A noise excess lasts for as long as the rate is high. The bumps
of arms A and A′ peak at step 6, before the warmup is over, and are past
by step 12, with the rate at its peak. Only a fifth to a quarter of the
rise comes back. The rest stays, and the loss climbs on from there. Now
look at arm B, which has the rate, the warmup and the cold optimizer of
arm A. At step 6 its web loss has risen by a quarter as much. Its first
steps were as large and as cold as those of arm A. They pointed
elsewhere. Most of what we called a bump is therefore neither noise nor a
disturbed optimizer. It is better read as forgetting in a hurry: large
first steps in the direction of the new text, which a quarter of old text
in the batch is enough to turn.

One would still expect that whatever the rate caused heals as the rate
decays. The last column says otherwise. Arms A and A′ end *above* their
bump, by 0.04 and 0.02 nats. Arm C ends a few thousandths of a nat below
its peak, but its loss was lowest between steps 45 and 60, at nearly the
full rate, and has crept up since. In none of the three arms without
replay did the web loss fall during the decay. Arm B has no bump by our
definition. Its web loss was still rising at step 30, the last evaluation
inside the window, which the table therefore lists as its peak. But
recall where its curve went afterwards: it turned around after a quarter
of the run, with the rate still at nine tenths of its peak, and came down
until the end. If the decay gave anything back, the forgetting that went
on beside it used it up. What the data took, only data gives back.

### Replay on the Frontier

Now for the two coordinates with their intervals. The cell prints the
gain and the forgetting of every arm, the difference between the two
seeds of arm A, and the gain and forgetting of arm B as fractions of arm
A's. The plot places the arms in the plane of the quadratic model.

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

Arm A gains 0.31 nats per token on traces and forgets 0.21 on web text. A
quarter of replay keeps 97% of this gain and leaves 19% of the
forgetting. The intervals are narrow, and the two seeds of arm A differ
by 0.002 at most. A tenfold lower rate also cuts the forgetting to about
a quarter, but arm C gives up more of the gain for it: 0.27 against the
0.30 of arm B. In the plot B lies above C and to its left, which is
better on both axes, and the intervals of the two arms do not overlap in
either coordinate.

The quadratic model predicted that a run with replay lies above the curve
which the runs without replay trace out as their rate varies. We do not
know that curve for runs of this length. We know three of its points, the
base at the origin, C and A, which the plot joins by a dashed line. They
suffice to bound the answer from both sides.

The bound from below needs no model. Among the runs without replay a
higher rate gave more gain and more forgetting. If that holds below the
rate of arm C as well, then a run without replay of the same length that
forgets as little as B gains less than C. Arm B gains 0.035 nats more
than C, so it lies at least that far above the curve.

For the bound from above the concavity of the quadratic model is of use.
If the curve is concave, it lies on or above its chords, and the straight
segments between our three points are the least that runs without replay
reach: what one would get by interpolating between the runs we made. B
forgets less than C, so the segment at its forgetting is the one from the
base to C. The curve passes between this segment and B, and the next cell
measures the whole distance.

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

Arm B lies 0.08 nats above the segment, with an interval from 0.07 to
0.09 and a seed spread of the gain that rounds to zero. The second line
of the output would repeat the test with A′ in place of A. Since B
forgets less than C, the segment in use ends at C either way. At equal
forgetting, then, a quarter of replay is worth between 0.035 and 0.08
nats of gain over a run without it, where the whole gain is 0.3. The
quadratic model predicted the direction, which is all we asked of it.

### Equal-Token Accounting

One objection remains. Arm B gained 3% less than arm A, and it also read
25% fewer trace tokens, 60 million instead of 80. Is the small loss in
gain a cost of replay or of fewer tokens? Replay tokens are not domain
tokens, and a comparison at equal total tokens mixes the two questions.
We can separate them because the streams keep their order. At step 229
arm A had read almost exactly the trace windows that arm B read in its
whole run. Arms A and A′ were given a full evaluation at that step, and
the cell compares it with the end of arm B. Its last line gives the
learning rate of each arm at the point of comparison, as a share of the
peak.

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

At 60 million trace tokens the three trace losses are 1.36, and they
differ by about as much as the two seeds do. The tokens account for the
3%. On web text arm B is 0.17 nats lower at this point.

The third line is a warning about the first. Arm A is caught three
quarters into its run, at 24% of its peak rate, whereas arm B has
finished its decay, and the last part of a decay still lowers the loss.
The comparison therefore flatters B. We can bound by how much.
Twenty million more tokens and the rest of the decay lowered the trace
loss of arm A by a further 0.01 nats, so a fully decayed arm A at 60
million tokens would lie at most 0.01 nats below the value that we
measured. Whatever replay costs per domain token, it is at most about a
hundredth of a nat, on a gain of 0.3.

### The Cloze Suite

The six tasks of the opening are multiple-choice tasks scored by
likelihood. The model never writes. Each option is offered in turn as the
continuation of the question, and we take the one to which the model
gives the highest probability. This is the *cloze* format of
:numref:`subsec_lm_loglik`, and we call the six tasks the cloze suite.
They test general knowledge, none of it about reasoning traces, and are
thus a third instrument for forgetting beside the two losses. The cell
gives each arm's change of the mean accuracy against the base, every task
weighing the same, with an interval from resampling the items in pairs.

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

By its interval arm A has *gained* 1.3 points, and the interval excludes
zero. Before we look for an explanation, recall the table of arms. Arm
A′, the same run with another order of the data, stands at 61.7% against
the 61.6% of the base. Two seeds of one configuration differ by as much
as the effect. An interval over items says how well we have measured one
checkpoint. It does not say how much that checkpoint owes to its seed,
and for this there is no substitute for a second run. Arm B shows no
change. Arm C shows a gain of 0.9 points, which we cannot check in the
same way, since it has no second seed.

The suite, then, did not move in any direction that we can stand behind,
while the web loss rose by a fifth of a nat. For forgetting of this size
the loss is by far the finer instrument. Later in the section we will
meet forgetting that is large enough for a suite to register.

### Cold Restarts and the Branch Point

Two claims from the beginning of the section are still untested: that a
cold start harms a trained model, and that a saved state with its moments
avoids the harm. A released model can test neither, because it comes
without moments and without a state from its constant phase. Our
reference model has both. We therefore repeat the experiment on a small
scale, with the reference model of 138 million parameters as the base
(`r2` in the code). Its traces are of the same kind, long ones from
OpenThoughts3 without the short solutions, written as plain text for its
tokenizer. A window has 1,024 tokens, and an arm reads 12 million. The
dictionary `ARMS_T1` holds seven arms.

- A, A′ and A″ start from the final checkpoint with fresh moments, 10
  steps of warmup to a peak of $3 \times 10^{-4}$ and a cosine decay, as
  a continued run of a released model must. Their three orders of the
  data give the yardstick.
- B is A with a quarter of replay.
- `cold` starts from the final checkpoint at $6 \times 10^{-4}$, the peak
  rate of the reference run, from the first step, without warmup and with
  fresh moments. This is what one gets by loading a checkpoint into the
  training script and pressing start.
- `branch` starts from the state saved at step 5,100, moments included,
  and continues at $6 \times 10^{-4}$ with a linear decay to zero.
- `cold-plateau` takes the weights of that state with fresh moments, at
  the same rate and with the same schedule. It differs from `branch` in
  the moments and in nothing else.

The first table gives the bump of each arm and its final losses. The
second gives, for two pairs of arms, the largest gap between their
general losses during the first 40 steps, and for comparison the largest
gap between any two seeds of arm A.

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

The pair that differs only in its moments tests the second claim. With
fresh moments the general loss jumps by 0.6 nats at the very first step,
and with the stored moments there is no bump at all. The largest gap
between the two is seventeen times the largest gap between seeds. It is
the moments in the file that make a branch cheap. The weights alone do
not. The damage also lasts: at the end of the run the arm with fresh
moments is still 0.2 nats worse on web text than its partner, 3.88
against 3.68, and has learned the traces no better.

The cold restart from the final checkpoint, which is the first claim, is
worse still: 0.94 nats in one step, where arm A with its ten steps of
warmup shows no bump. This comparison is less clean, since `cold` also
runs at twice the peak rate of A, but the size of the gap leaves little
doubt about the advice. Never restart a decayed checkpoint at its old
peak rate. Warm up, or branch from a saved state with its moments if
there is one.

A branch avoids the shock, and the table also shows what it does not do.
The state of step 5,100 was saved before the decay of the reference run,
so `branch` started from a worse model than arm A, and it then ran at
twice A's rate. It ended 0.11 nats above arm A on web text, 3.68 against
3.57, and 0.01 nats below it on the traces. A saved state spares a run
the cold start. It does not make the run forget less.

The rest of the table repeats the findings for Qwen3 on a model a quarter
of its size, with another tokenizer and with long traces only. A quarter
of replay leaves about a fifth of the forgetting, 0.1 nats instead of
0.5, at 0.03 nats of trace loss. One column behaves differently. The loss
on the book *falls* in every arm, by 0.3 to 0.5 nats. A likely reason is
that traces full of mathematics and code resemble a textbook on deep
learning more than the pages of this model's corpus did. Whether a text
counts as old or as new domain depends on the model.

## Mid-Training Stages

What we did to Qwen3-0.6B-Base for two hours, the laboratories that train
base models do for weeks, and several times in a row. Their recipes
divide pretraining into stages that differ in mixture and schedule, and
the later stages have come to be called *mid-training*: after the bulk of
pretraining, and before the supervised stages that turn a base model into
an assistant. The word covers two operations, which are worth keeping
apart.

The first is a late stage on a richer mixture that still contains general
text, with the learning rate decaying. Llama 3 used such a stage as an
instrument. To judge a candidate dataset, its authors *annealed* a
half-trained model: they decayed its learning rate to zero over 40
billion tokens, 30% of them from the candidate and 70% from the default
mixture, and evaluated what came out
:cite:`Grattafiori.Dubey.Jauhri.ea.2024`. OLMo 2 calls its second stage
mid-training. The stage takes 5 to 10% of the compute of the whole run.
It trains on 50 to 300 billion tokens, about half of them filtered web
text and the rest papers, encyclopedia articles, instruction data and
mathematics, while the rate decays linearly to zero :cite:`OLMo.2025`.
The late stages of Olmo 3, Qwen3 and SmolLM3 are of the same kind
:cite:`OLMo3.2025,Yang.Li.Yang.ea.2025,Bakouch.Patino.Lozhkov.ea.2025`,
and :numref:`tab_lm_cpt_stages` lists them.

The second operation changes the format and the task. The *reasoning
stage* of SmolLM3 takes the base model after all of the above and trains
it on 35 billion tokens of reasoning traces, among them the collection
from which our arms drew. It reads them four times over, in the chat
format and with no general text at all. In the two properties that
:numref:`tab_lm_cpt_stages` lists, it is our arm A with nearly two
thousand times the tokens.

:Late pretraining stages of released models and the two arms of this section, by the two properties that decide what a stage costs on general text.
:label:`tab_lm_cpt_stages`

| Stage | Tokens | General text in the mixture | Chat markers in the data |
|---|---|---|---|
| Llama 3, annealing experiments | 40B | 70% default mixture | not stated |
| OLMo 2, stage 2 | 50B to 300B per run | about half web, plus papers and encyclopedia | not stated |
| Qwen3, stage 2 | about 5T | not published | not published |
| Olmo 3, stage 2 | 100B | a third web pages and papers | no: tested and removed |
| SmolLM3, stage 3 | 1.1T | 63% web | not stated |
| SmolLM3, reasoning stage | 140B (4 × 35B) | none | yes |
| This section, arm A | 80M | none | yes |
| This section, arm B | 80M | 25% web | yes |

### The SmolLM3 Trajectory

A table of recipes says what was done. What each stage did to the model
could long be judged only from the final model. SmolLM3, a model of 3
billion parameters, is among the few releases that let us look. Its
authors published a checkpoint at the end of every stage, with the
configuration and the training logs of each. We read six of them. Three
are the ends of the pretraining stages. Two are the stages that extend
the window from 4K to 32K and then to 64K tokens, LC 32K and LC 64K in
the output. The last is the end of the reasoning stage, which the
repository calls mid-training. The checkpoints of the supervised stages
that follow are no longer base models, and we leave them aside.

Each checkpoint is read with the instruments of the arms.

- `cloze` is the mean accuracy on a cloze suite of six tasks. Five are
  those of the arms, and MMLU takes the place of SciQ.
- GSM8K is asked in the two formats, with the columns of the arms. The
  chat budget is 4,096 new tokens here, a quarter of the arms'.
- Bits per byte (:numref:`subsec_lm_bpb`) are the loss in bits divided by
  the bytes of the text, a unit that does not depend on the tokenizer.
  They are measured on web text, on scientific papers, on the held-out
  sections of the book, and on the first 2,048 tokens of each of our 500
  held-out traces.
- Three checkpoints also get a harder test: the 376 problems of MATH-500
  :cite:`Lightman.Kosaraju.Burda.ea.2024` whose answer is a number, with
  four worked examples in the completion format
  :cite:`lewkowycz2022solving` and a chat budget of 8,192 tokens.

One caveat belongs to the last column of the output. The reasoning stage
trained on OpenThoughts3, so the held-out traces, which our arms never
saw, are training documents of the last checkpoint. The plot therefore
labels them "traces (seen)". For that checkpoint the column measures the
fit to its own training data. What it has learned must be judged on
GSM8K and MATH-500, which are test sets, with the reservation that both
have been public for years (:numref:`subsec_lm_eval_contamination`).

The column `tokens` is reconstructed from the published configurations,
as steps times the 2.36 million tokens of a step, plus the 140 billion of
the reasoning stage, and `ctx` is the training window. The second block
of the output is MATH-500.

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

Reading down the columns, three things catch the eye. The 8-shot score
climbs through the pretraining stages, the chat score appears from
nothing in the first long-context stage, and at the last checkpoint
almost everything moves at once. Before we interpret differences between
rows we want their intervals. The next cell gives the change between
adjacent checkpoints: in points for the accuracies, with the items
paired, and in percent for the bits per byte, with the documents paired
and a star where the 95% interval excludes zero.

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

We go through the stages in order.

*The pretraining stages.* From the first stage to the second the share of
mathematics in the mixture rises from 3% to 10%, and in the third to 13%,
now with instruction and reasoning data
:cite:`Bakouch.Patino.Lozhkov.ea.2025`. GSM8K with eight examples
follows: 19%, 41%, 70%. The third stage, the decay, is the only stage
that improves everything. The cloze mean rises by 2.5 points, and the
bits per byte fall on web text, on papers and on the book, by 2 to 7%.

*The long-context stages.* These 100 billion tokens leave the cloze mean
and the 8-shot score of GSM8K where they were: both change by less than
their intervals. The bits per byte on general text rise by tenths of a
percent. On MATH-500 the completion score rises by 5 points, with an
interval that reaches down to 1. The chat column jumps from 0 to 65%, and
this is not a jump in ability. At the end of stage 3 the model answers a
chat question by thinking without end, and 99% of its replies are cut.
One stage later it closes the block and answers. Why should a longer
window teach a model to stop thinking? We cannot tell from outside, but
the window is an unlikely teacher. Both long-context stages also raised
the share of mathematics, code and reasoning data in their mixture
:cite:`Bakouch.Patino.Lozhkov.ea.2025`, and reasoning data had entered
the recipe only one stage earlier. In which format it came, the published
description does not say. What we can say is that the format was learned
here, and the 8-shot column shows that the arithmetic was there before.

*The reasoning stage.* On general text the last stage is expensive. The
cloze mean falls by 7 points, and each of the six tasks falls, by about 5
to 10 points (the thin lines of the plot). Bits per byte rise by about
30% on web text and on papers and by about 70% on the book, the same
sections whose loss our arm A raised by 7%. On the traces, which the
stage has shown the model four times, they fall by 30%.

What did the stage give in return? In the completion format GSM8K rises
by 7 points. In the chat format it does not rise: 72% before and 68%
after, a difference whose interval contains zero. The other columns say
why. The median reply has grown from about 800 tokens to about 2,500, and
the share of cut replies from 7% to 30%. Of the replies that do finish,
about 96% are right, against 77% before. With forced answers the accuracy
rises from 83% to 92%, and this change of 9 points is resolved: its
interval excludes zero.

The model has learned to think three times as long. On grade-school
problems and within 4,096 tokens that is of no use, and the model needs
to be told to stop. On the harder problems of MATH-500, with twice the
budget, the longer thinking counts: the chat score rises by 12 points and
the forced score by 14, while the completion score stays where it was.

A budget is therefore part of a score. The same two checkpoints are tied,
or 9 points apart, or 12, depending on the task and on what is done with
a reply that is still thinking when its tokens run out. The decoding
belongs to the score as well. With greedy decoding in place of sampling,
in a run that we do not show, the same comparison on GSM8K came out as a
loss of 15 points with an interval that excluded zero. A comparison of
reasoning models that does not state budget, decoding and the treatment
of cut replies has not said what it measured.

Set beside our four arms, the reasoning stage looks familiar. It is the
one stage of SmolLM3 without general text, and the one whose loss on
general text is more than a fraction of a percent. The third stage, with
63% web text, lost nothing while it added mathematics. Arms A and B
showed the same contrast on a small scale, and they are the evidence for
what replay does, because they differ in nothing else. The trajectory
cannot tell us that replay would have spared SmolLM3 this loss, since
nobody ran the stage twice. Nor is the loss a price of reasoning data as
such. Olmo 3 put thinking traces and instruction data, 8% and 6% of the
tokens, into a stage with a third of general text. Its authors report
that the base model then scored better on every one of their measures
than without them :cite:`OLMo3.2025`.

### Calibration

A loss on web text that rises by a third can mean two things. The model
may have lost knowledge, so that the right token no longer ranks high. Or
it may know as much as before and have become too sure of itself, placing
so much probability on its first choice that every miss is costly. The
two call for different repairs, and they can be told apart without any
training.

The tool is the temperature of :numref:`subsec_lm_hf_generate`, a
constant by which the logits are divided before the softmax. A
temperature above one flattens every prediction, and a temperature below
one sharpens it. No temperature changes the order of the tokens, so it can
repair confidence and nothing else. Whether there is confidence to repair
shows in two averages over a text: the loss, which is the surprise that
the model meets, and the entropy of its predictions, which is the
surprise that it expects. With $\lambda$ for one over the temperature,
the two are tied by an identity,

$$\textrm{mean loss} - \textrm{mean entropy} = \lambda\,\frac{\textrm{d}}{\textrm{d}\lambda}\,\textrm{mean loss},$$

which Exercise :exref:`ex_lm_continued_pretraining-calibration` derives
in two lines. Read it at temperature one. A model whose entropy equals
its loss sits at a stationary point of the loss, which is its minimum,
since the loss is convex in $\lambda$: no temperature improves it, and we
call the model *calibrated* on that text. A model whose entropy is below
its loss expects less surprise than it meets. The right-hand side is
positive, so a smaller $\lambda$, that is a higher temperature, lowers
its loss.

The cell takes the checkpoints before and after the reasoning stage and
three kinds of text: web pages, the book and the traces. For each it
prints the loss and the mean entropy in nats per token and the share of
tokens on which the most probable prediction was right (`top-1`). Then
come the temperature with the lowest loss on the grid 0.8, 1, 1.25, 1.5
and 2 (`best T`), the loss at that temperature, and under `recovered` the
share of the rise in loss over the stage that this temperature takes
back. The plot shows entropy against loss for all six checkpoints and all
four kinds of text.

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

Before the reasoning stage the model is calibrated on general text. Its
entropy and its loss agree to within 0.01 nats, at 2.17 on web text and
at 1.71 on the book, and the best temperature is 1. In the plot the five
earlier checkpoints lie on the diagonal for web text, papers and the
book.

After the stage the model expects 1.66 nats of surprise per token of web
text and meets 2.88. On the book it expects 0.98 and meets 2.94. This is
overconfidence on a large scale, and a higher temperature does help: 1.25
on web text and 1.5 on the book. But it takes back only a quarter to a
third of the rise. The rest is beyond the reach of one temperature, and
much of it is ranking. The most probable token is right 46% of the time
on web text, where it was right 52% of the time before, and no
temperature changes which token comes first. Both readings were true,
then, and we can give their sizes. Of the loss that the reasoning stage
cost on general text, a quarter to a third is confidence that a single
number repairs. The larger part is not.

Where does the confidence come from? The last row answers. On the traces
the model has a loss of 0.71 and an entropy of 0.70 after the stage: on
its training text it is calibrated. Traces are far more predictable than
web pages. The stage showed the model nothing else for 140 billion
tokens, and the model learned the confidence that is right for them and
carried it to text where it is wrong.

The diagnostic needs nothing but forward passes, and it applies to any
model that was continued or fine-tuned. Compare entropy with loss on the
old text and find the best temperature before concluding from a higher
loss that something was forgotten.

### Stored Results and a Live Check

Every number of this part came from stored results, since six checkpoints
with thousands of sampled replies each take many hours. Stored results
should be open to checking, so the last cell generates a few of them
again. It loads the two checkpoints around the reasoning stage and
answers the first 32 of the 500 GSM8K problems in both formats under the
stored settings. The 32 are answered in one batch, as they were in the
stored run, and this matters. In bf16 the logits of a reply depend
slightly on the replies that share its batch
(:numref:`subsec_lm_nondeterminism`), and although every problem has its
own sampling seed, a seed fixes the random numbers and not the logits.
One near-tie that falls the other way changes the rest of a reply. The
cell prints the live accuracy with a 95% interval, the stored accuracy on
the same 32 problems, and the stored accuracy on all 500.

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

On the same problems the live and the stored accuracies agree in all four
rows. This holds on the type of GPU that produced the stored run; on
another type near-ties may fall differently. Three of the four accuracies
on all 500 problems lie inside the interval of the 32, and the chat score
of the last checkpoint lies two points above its interval. Thirty-two
problems give an interval of about 16 points to either side, these 32
happen to be hard ones for that checkpoint, and one near miss among four
intervals of 95% is no cause for alarm. What the cell establishes is
narrower and firmer: the stored replies can be generated again.

One cost of the reasoning stage escaped every instrument of this section.
The authors of SmolLM3 found that the model had become worse at using
long inputs. They traced the loss to the reasoning stage and released a
weighted average of two checkpoints to undo it
:cite:`Bakouch.Patino.Lozhkov.ea.2025`. The ability in question was only
one stage old. It came from the 100 billion tokens of the long-context
stages, and :numref:`sec_lm_long_context` runs such a stage on the
reference model. Of those stages we have measured what they left alone
and the chat format that appeared in them. What they were for, the use of
a window sixteen times as long, we have not tested at all.

## Summary

A finished model that is continued on new text learns the new domain
quickly and starts to forget general text within its first steps. We
measured the two as gain and forgetting, differences of held-out losses
against the base model with intervals over documents. How much is
forgotten depends on the directions in which the model moves, and replay
tells the optimizer which directions are costly: on Qwen3-0.6B-Base a
quarter of replay kept 97% of the gain on reasoning traces with a fifth
of the forgetting, and did better on both counts than a tenfold lower
learning rate. The schedule matters at the start, where a cold optimizer
needs warmup or its stored moments, but no schedule took back what the
data had caused. What the arms learned was a format in which to use what
the model knew, and it took the right instruments to see that: losses
where a cloze suite moved by no more than two seeds differ, and for
generated answers a stated budget, decoding and list of stops. The public
stages of SmolLM3 show the same trade-off at full size, where the one
stage without general text raised the bits per byte of general text by 30
to 70%, a quarter to a third of it through overconfidence that one
temperature repairs.

## Exercises

1. **The frontier with one weight.** In the model with one weight the
   normalized gain and forgetting satisfy $\gamma = 2\sqrt{\phi} - \phi$.
    1. Show that the curve is concave. From which $\phi$ on does a further
       unit of forgetting return less than a unit of gain, and how far has
       the model moved at that point?
    1. Gradient flow on $\ell_{\textrm{d}}$ starts at the base model and is
       stopped at time $u$. Show that it ends on the same curve, and
       express $s$ by $u$. For $h_{\textrm{g}} = 10\,h_{\textrm{d}}$,
       which replay share ends at the same point as a flow stopped at
       $s = 1/2$?
    1. Two runs without replay give the points C and A of a concave curve
       through the origin, C with less forgetting. Show that the chord
       from C to A lies on or below the curve between them, and that the
       line from the origin through C lies on or above the curve beyond
       C. Why is the second line useless as a test for a run with replay?

1. **Curvatures of the same shape.** Consider the quadratic model with
   several weights.
    1. Derive $\boldsymbol{\theta}_r$ by setting the gradient of the
       mixture to zero.
    1. Show that for $\mathbf{H}_{\textrm{g}} = c\,\mathbf{H}_{\textrm{d}}$
       the replay solutions lie on the straight line from the base to
       $\boldsymbol{\theta}_{\textrm{d}}$. Conclude that for
       $\mathbf{H}_{\textrm{d}} = \mathbf{I}$ replay then offers nothing
       over stopping early.
    1. In the example of the text, replace the optimum of the domain by
       $(1, 0)$ and then by $(0, 1)$. What can replay do in each case?
       State in one sentence which property of a domain decides how much
       replay helps.

1. **Warmup and the noise excess.** SGD runs on
   $\tfrac12 h\theta^2$ with gradient noise of variance $\sigma^2/b$. It
   starts at the minimum, and its learning rate rises linearly from zero
   to $\eta$ over $w$ steps.
    1. Derive the recursion
       $v_{t+1} = (1 - \eta_t h)^2 v_t + \eta_t^2\sigma^2/b$ for the
       variance $v_t$ of $\theta$.
    1. Show that the excess loss at the end of the warmup is of order
       $\eta^2 w$ when $\eta h w \ll 1$, and approaches the stationary
       value $\eta\sigma^2/4b$, of order $\eta$, when $\eta h w \gg 1$.
    1. Two runs differ tenfold in their peak rate. Which ratio of their
       bumps does each regime predict? We measured between 3 and 4. What
       does this say about the bump of our arms?
   :exlabel:`ex_lm_continued_pretraining-warmup`

1. **The first step of a cold restart.** AdamW starts with both moments at
   zero and with bias correction.
    1. Show that the first update moves every weight by $\eta$ in the
       direction opposite to the sign of its gradient, as long as the
       gradient is large against $\epsilon$.
    1. In the stable phase of the reference run the RMS of an update was a
       little less than a quarter of the learning rate
       (:numref:`sec_lm_reference_model`). By which factor is the first
       step of the arm `cold` larger than a step of that phase? Name a
       second property, apart from its size, in which this step differs
       from a step with warm moments.
    1. With $\beta_2 = 0.95$, after how many steps has the second moment
       reduced the weight of its first gradient to $1/e$? A linear warmup
       of 10 steps multiplies the first step by 0.1. Use both numbers to
       explain why the arms with warmup show no bump in the small-scale
       table while `cold` and `cold-plateau` do.
   :exlabel:`ex_lm_continued_pretraining-cold`

1. **Entropy, loss and temperature.** A model predicts
   $p_\lambda(v) \propto \exp(\lambda z_v)$ from logits $z_v$, where
   $\lambda$ is one over the temperature.
    1. For one token with target $y$, write the loss and the entropy of
       $p_\lambda$ in terms of $z$ and $\log\sum_v \exp(\lambda z_v)$, and
       show that their difference is $\lambda$ times the derivative of
       the loss with respect to $\lambda$. Averaging over a text gives
       the identity of the text.
    1. Show that the mean loss is convex in $\lambda$. Conclude that at
       the best temperature the mean entropy equals the mean loss.
    1. Before the reasoning stage SmolLM3 has a loss of 1.02 nats and an
       entropy of 0.88 on the traces, yet the best temperature on our
       grid is 1. Is this a contradiction? Estimate from the identity in
       which direction the best temperature lies, and say why the grid
       cannot show it.
    1. Temperature scaling is the standard repair for a miscalibrated
       classifier :cite:`Guo.Pleiss.Sun.Weinberger.2017`. It took back a
       quarter to a third of the loss that the reasoning stage cost on
       general text. Describe a model for which it would take back all of
       it, and one for which it would take back nothing.
   :exlabel:`ex_lm_continued_pretraining-calibration`

1. **Stops and scorers.** A model answers the last question of an 8-shot
   prompt with the text `She has 18 dollars. The answer is 18`, followed
   by a line break, `</think>`, a boxed 18, `<|im_end|>`, and then a new
   line `Q:` with a question that contains the numbers 12 and 5.
    1. What does a scorer extract that takes the last number of the
       reply, if generation stops only at the token budget? What if it
       stops at `Q:`?
    1. A harness applies the pattern `The answer is (\-?[0-9\.\,]+).` and
       takes the first group. What does it extract from the reply above?
       What would it extract if the model had written a full stop after
       the 18? Explain the difference, and repair the pattern.
    1. Write the list of stop strings for a base model that was continued
       on documents in the chat format of this section. Which of them
       would be wrong for the chat format itself?
    1. The share of leaked replies of an arm is 20%, and its accuracy is
       5 points below the base. Describe the table that decides whether
       the leak is the cause, and the two outcomes that it can show.

1. [code] **The replay share.** The quadratic model predicts how gain and
   forgetting move with the replay share $r$.
    1. Before running anything, sketch forgetting and gain against $r$
       for the example with two weights. Where does the first tenth of
       replay take most of its effect?
    1. Run the small-scale experiment at $r \in \{0, 0.1, 0.25, 0.5\}$.
       The cell with `ARMS_T1` trains instead of loading stored
       results when the environment variable `D2L_RERUN` is set to
       `cpt-t1`, and it then trains every arm of `ARMS_T1`, so reduce the
       dictionary to arm A and three copies of arm B with their shares.
       Each arm keeps a folder `../data/lm/rerun/ch21/cpt/t1-<arm>` that
       records its configuration, and the library refuses to train
       another configuration into it, so give the new arms names of their
       own, such as `B10` and `B50`.
    1. Compute gain and forgetting with `d2l.forgetting_gain` and plot
       them against $r$ with their intervals. Does the forgetting fall
       fastest at small shares, as the model says? Is the arm at
       $r = 0.5$ still above the chord of the others at equal total
       tokens, and at equal domain tokens? For the second comparison read
       the losses of arm A from `t1.logs` at the step where its
       `domain_tokens` match those of the replay arm at its end. The logs
       hold the three losses of every arm at every fifth step.

1. **A stage for long inputs.** The long-context stages of SmolLM3 left
   its cloze scores unchanged, and its reasoning stage lowered them.
   Design a stage that teaches the reference model windows of 16K tokens
   with the choices of this section.
    1. Which share of the stream should be long documents, and which
       short replay? What would each extreme cost?
    1. From which state would you start, and with which schedule?
    1. Name two measurements that would show within the first tenth of
       the run that the stage damages what the model could do before, and
       one that would show that it uses the longer window.
       :numref:`sec_lm_long_context` carries out such a stage.

<!-- slides -->

::: {.slide}
::: {.cover}
[Dive into Deep Learning · §21.4]{.kicker}

What a new domain costs in what the model knew<br>**re-warming · replay · gain against forgetting · mid-training stages · calibration**
:::
:::

::: {.slide title="A Finished Model Trained On"}
[The question]{.kicker}

Qwen3-0.6B-Base is continued on reasoning traces: a question, then a long
think-aloud solution between chat markers. After 15 steps, about one
ten-millionth of its pretraining tokens:

@!continued-pretraining-opening

::: {.d2l-note .rule}
The new domain is learned quickly, the loss on old text rises at once, and
six multiple-choice tasks see none of it. Two decisions are ours: the learning
rate, which has to start again, and the data, where a share of old text
(*replay*) decides how much is forgotten.
:::
:::

::: {.slide title="A Continued Run Starts Cold"}
[Schedule]{.kicker}

A released model is weights only. Its learning rate had decayed to zero, and
its AdamW moments are not in the files.

- **Cold optimizer:** at its first step Adam divides one gradient by its own
  magnitude, so every weight moves by the full learning rate. In the stable
  phase of a run the typical move is under a quarter of the rate. Warmup
  keeps the first moves small.
- **The rate itself:** at a constant rate $\eta$ the weights fluctuate
  around a minimum. For SGD on a quadratic the loss exceeds its minimum by
  $$\mathbb{E}[\ell] - \ell^* \approx \frac{\eta\,\textrm{tr}\,\boldsymbol{\Sigma}}{4b}$$
- **Prediction:** early in a continued run the loss on the *old* data
  rises, and more at a higher peak rate. This is the *re-warm bump*.

::: {.d2l-note}
A run that saved its full state in a constant phase, moments included, can
continue from it with neither problem. A released model offers no such
state.
:::
:::

::: {.slide title="Gain and Forgetting with One Weight"}
[Quadratic model]{.kicker}

The base sits at $\theta = 0$, a minimum of the general loss
$\tfrac12 h_{\textrm{g}}\theta^2$. The domain loss
$\tfrac12 h_{\textrm{d}}(\theta - \Delta)^2$ wants $\theta = \Delta$. A run
ends at a fraction $s$ of the way.

- **Forgetting** (rise of the general loss, as a fraction of its value at
  $s = 1$): $\phi = s^2$. **Gain** (fall of the domain loss, normalized
  alike): $\gamma = 2s - s^2$.
- **Frontier**, the largest gain at a given forgetting, free of both
  curvatures and of the distance:
  $$\gamma = 2\sqrt{\phi} - \phi$$
- **Concave**, with slope $1/\sqrt{\phi} - 1$: a tenth of the way gives 19%
  of the gain for 1% of the forgetting, half the way 75% for 25%.

::: {.d2l-note .rule}
The base is at a minimum of the old loss, where that loss is flat. The first
steps away are nearly free, and the last ones are expensive. With one
weight, replay and stopping early pick points of the same curve.
:::
:::

::: {.slide title="Two Weights: Replay Goes Far Where It Is Flat"}
[Quadratic model]{.kicker}

Replay at share $r$ minimizes $(1 - r)\,\ell_{\textrm{d}} + r\,\ell_{\textrm{g}}$:
an average of the two optima, each weighted by its share and its curvature.

::: {.cols .vc}
::: {.col}
- **Example:** the general loss has curvatures 10 and 0.1, the domain loss
  1 and 1, and the domain optimum is $(1, 1)$.
- **Replay at $r = 0.25$:** the steep weight goes 23% of the way, the flat
  one 97%. **Stopping early** moves both by the same fraction.
- **At a forgetting of 0.2:** replay has 0.66 of the possible gain,
  stopping early 0.36.
- **Frontier:** no point has more gain than replay at the same forgetting.
:::

::: {.col .fig}
@!continued-pretraining-quadratic[out=2]
:::
:::

::: {.d2l-note .rule}
Replay does not hold the model back. It tells the optimizer in which
directions the old loss is steep, and the model goes far in the others.
:::
:::

::: {.slide title="A Mixture That Is a Function of Seed and Step"}
[Replay stream]{.kicker}

A coin flip per window makes the position in each stream depend on every
earlier flip, and a resumed run then reads other data.

- **Counts:** at step $t$ the number of windows per stream is multinomial,
  from a generator seeded by the run's seed and $t$. No earlier step is
  needed to compute it.
- **Positions:** the cursor of a stream at step $t$ is the prefix sum of its
  counts, and each stream keeps its own shuffled order.

@!continued-pretraining-mix-check

::: {.d2l-note}
A quarter of 128 windows is 32, give or take about 5 per batch. An arm with
replay reads the same domain windows as an arm without, in the same order,
and gets through three quarters as many.
:::
:::

::: {.slide title="Gain and Forgetting as Paired Estimates"}
[Measurement]{.kicker}

- **Gain:** loss of the base on held-out domain text minus that of the
  continued model. **Forgetting:** loss of the continued model on general
  text minus that of the base. Both are in nats per token.
- **Interval:** the tokens of a document are not independent, so whole
  documents are resampled, with the same resamples for the base and for
  every arm. Every difference is then a paired one.
- **Test on planted data:** 400 made-up documents per set and an arm that is
  better by 0.05 nats per token on the domain set.

@!continued-pretraining-estimator-check
:::

::: {.slide title="A Reasoning Trace Is One Conversation"}
[Four runs]{.kicker}

Every training document is a chat conversation. One of the shortest, with
most of its working left out:

- **User turn:** `<|im_start|>user`, the question (Alex has 4 new shirts,
  Joe has 3 more than Alex, Ben has eight more than Joe; how many has
  Ben?), then `<|im_end|>`.
- **Assistant turn:** `<|im_start|>assistant`, then `<think>` and the
  working, hundreds to thousands of tokens of it in a long trace.
- **End:** `</think>`, the boxed answer 15 and `<|im_end|>`.

::: {.d2l-note}
The model learns this tail along with the reasoning. Every document closes
its think block, because a model trained on traces that were cut off writes
replies that never finish thinking.
:::
:::

::: {.slide title="The Data: Long Traces and Short Solutions"}
[Four runs]{.kicker}

@!continued-pretraining-data

- **60% of the tokens** are complete traces of at most 8,192 tokens from
  OpenThoughts3-1.2M, where QwQ-32B wrote 16 solutions to each of 75,000
  questions. **40%** are short solutions that Qwen3-8B wrote for the
  human-written training problems of GSM8K, MATH and AQuA-RAT, kept only
  when the answer matched the reference.
- **Filter:** documents that share 13 words in a row with a test problem of
  GSM8K or MATH-500 are dropped.
- **Three evaluation sets:** held-out traces (the new domain), FineWeb-Edu
  (general text), and held-out sections of this book, on which no arm trains.
:::

::: {.slide title="Four Arms on Qwen3-0.6B-Base"}
[Four runs]{.kicker}

All arms start from the same weights and read 80M tokens in 305 steps, with
10 steps of warmup, a cosine decay to a tenth of the peak and fresh moments.

::: {.d2l-note}
Arm A′ measures nothing new. Its distance from A is the size below which no
other difference means anything.
:::

| arm | peak learning rate | replay | data order | role |
|---|---|---|---|---|
| A | $10^{-4}$ | 0 | seed 0 | the plain continued run |
| B | $10^{-4}$ | 25% | seed 0 | replay |
| C | $10^{-5}$ | 0 | seed 0 | forgets less by moving less |
| A′ | $10^{-4}$ | 0 | seed 1 | the yardstick |
:::

::: {.slide title="More Rate, More of Both"}
[Results]{.kicker}

@!continued-pretraining-arms[out=2]

::: {.d2l-note}
Trace loss 1.66 → 1.35 (A) and 1.40 (C). Web loss 2.65 → 2.86 (A), 2.70 (C)
and 2.69 (B, with replay). A and A′ agree to 0.002. The book, on which no
arm trained, rises too, by 0.14 nats (A), 0.08 (B) and 0.04 (C): replay of
web pages protects web pages best.
:::
:::

::: {.slide title="Asking a Base Model: Where a Reply Ends"}
[Evaluation]{.kicker}

A model trained on chat-formatted documents may end a plain 8-shot answer
with the tail of those documents (a closed think block, a boxed answer, the
end-of-turn marker) and then write on.

1. **Stop** generation at the delimiter of the prompt (`Q:`), at the
   end-of-document token and at every chat marker the model may have seen.
2. **Score** only the text before the stop.
3. **Report** the share of replies that ended at a chat marker, and check
   whether those replies are less accurate before blaming them.

::: {.d2l-note}
The GSM8K tasks of lm-evaluation-harness stop at the delimiter, the
end-of-document token and the end-of-turn marker; OLMES adds a blank line.
This section adds the start-of-turn marker and the two think markers.
:::
:::

::: {.slide title="One Leak, Two Outcomes"}
[Evaluation]{.kicker}

::: {.d2l-note .warn}
The same leak costs everything or nothing, depending on stops and scorer.
Look for it whenever a model that has seen chat-formatted text is asked
with a plain prompt.
:::

| | Olmo 3: base model after a stage with chat markers | this section: the four arms |
|---|---|---|
| symptom | chat markers written at inference | up to 3% of 8-shot replies end at a chat marker |
| stops and scorer | answers could no longer be parsed | generation stops at the marker; the text before it is scored |
| GSM8K | 49 → 0 | 8-shot 2 to 4 points lower, intervals contain zero |
| leaked replies | not reported | 1 to 16 of 500 per arm, too few to stand apart |
| remedy | markers removed from the data | stops at every chat marker, and the check kept |
:::

::: {.slide title="GSM8K: a Format Learned, No Arithmetic Gained"}
[Results]{.kicker}

500 test problems. 8-shot: greedy, 256 new tokens. Chat: one user turn,
16,384 new tokens, sampled (temperature 0.6, top-p 0.95, top-k 20); a reply
that is cut or leaves its think block open has no answer. Forced: such a
reply is closed and asked for a number.

::: {.d2l-note}
In chat A, B and A′ gain 52 to 56 points and C gains 23. In the 8-shot
format every arm is 2 to 4 points lower with an interval that contains zero.
:::

| model | 8-shot | chat | chat, forced | cut at the budget | think block left open |
|---|---|---|---|---|---|
| base | 60% | 12% | 14% | 72% | 0% |
| A | 57% | 64% | 64% | 1% | 1% |
| B | 57% | 65% | 65% | 1% | 1% |
| C | 58% | 35% | 52% | 0% | 27% |
| A′ | 58% | 68% | 68% | 1% | 1% |
:::

::: {.slide title="The Re-Warm Bump Grows with the Rate"}
[Results]{.kicker}

Bump: the largest rise of the web loss over its starting value in the first
40 steps, counted only if the loss comes down again by more than 0.01 nats.

@!continued-pretraining-bump-table

::: {.d2l-note .warn}
Ten times the rate gives three to four times the bump, not ten. Arm B, with
the same rate and the same cold optimizer, has no bump: most of the early
rise is forgetting. Arms A and A′ end *above* their bump, and the decay
brings none of it back. What the data took, only data gives back.
:::
:::

::: {.slide title="Replay on the Frontier"}
[Results]{.kicker}

::: {.cols .vc}
::: {.col}
- **A:** gain 0.31 and forgetting 0.21 nats per token. The two seeds differ
  by 0.002 at most.
- **B, 25% replay:** 97% of A's gain and 19% of its forgetting.
- **C, a tenth of the rate:** gain 0.27, forgetting 0.05. B is better on
  both axes.
- **From below:** a run without replay that forgets as little as B gains
  less than C, so B lies at least 0.035 nats above the curve of such runs.
- **From above:** a concave curve lies on or above the dashed segments, and
  B lies 0.08 nats above its segment (interval 0.07 to 0.09).
:::

::: {.col .fig}
@!continued-pretraining-frontier[out=2]
:::
:::

::: {.d2l-note}
At equal forgetting a quarter of replay is worth between 0.035 and 0.08
nats of gain over a run without it, where the whole gain is 0.3.
:::
:::

::: {.slide title="Replay Tokens Are Not Domain Tokens"}
[Accounting]{.kicker}

Arm B read 60M trace tokens and arm A 80M. Streams keep their order, so at
step 229 arm A had read almost exactly the trace windows of arm B's whole
run.

@!continued-pretraining-equal-tokens

::: {.d2l-note}
At equal domain tokens the trace losses agree to within the seed spread:
the 3% of gain that B lacks are its missing tokens. Arm A is caught three
quarters into its run, at 24% of its peak rate, which flatters B by at most
0.01 nats.
:::
:::

::: {.slide title="A Suite Moves by as Much as a Seed"}
[Results]{.kicker}

Change against the base of the mean accuracy on the cloze suite, six
multiple-choice tasks scored by likelihood; items resampled in pairs:

@!continued-pretraining-suite-deltas

::: {.d2l-note .warn}
Arm A gains 1.3 points with an interval that excludes zero. Arm A′, the same
run in another data order, is at 61.7% against the 61.6% of the base. An
interval over items says how well one checkpoint was measured. It does not
say how much the checkpoint owes to its seed.
:::
:::

::: {.slide title="Cold Restart, Warmup and Branch"}
[Small scale]{.kicker}

The reference model (138M parameters) is continued on long traces for 12M
tokens. The saved state is that of step 5,100 in its constant phase, before
the decay, at the peak rate of $6 \times 10^{-4}$.

::: {.d2l-note .warn}
Fresh moments cost 0.6 nats at the first step and 0.2 nats at the end; the
largest gap between two seeds is 0.035 nats. Never restart a decayed
checkpoint at its old peak rate. Warm up, or branch with the moments. The
branch avoids the shock, but it does not forget less than arm A.
:::

| arm | start | bump of the web loss | web loss at the end |
|---|---|---|---|
| A, three seeds | final checkpoint, 10 steps of warmup to $3 \times 10^{-4}$ | none | 3.57 to 3.58 |
| `cold` | final checkpoint at $6 \times 10^{-4}$, no warmup, fresh moments | 0.94 nats | 3.91 |
| `cold-plateau` | weights of the saved state, fresh moments | 0.62 nats | 3.88 |
| `branch` | the saved state with its moments | none | 3.68 |
:::

::: {.slide title="Mid-Training: Two Operations under One Name"}
[Stages]{.kicker}

A late stage on a better mixture with general text still in it, or a change
of format and task. Both continue next-token training from a trained
checkpoint on a shifted mixture with a schedule set anew.

| stage | tokens | general text | chat markers |
|---|---|---|---|
| Llama 3, annealing experiments | 40B | 70% default mixture | not stated |
| OLMo 2, stage 2 | 50B to 300B | about half web, plus papers | not stated |
| Qwen3, stage 2 | about 5T | not published | not published |
| Olmo 3, stage 2 | 100B | a third web and papers | tested and removed |
| SmolLM3, stage 3 | 1.1T | 63% web | not stated |
| SmolLM3, reasoning stage | 140B | none | yes |
| this section, arms A and B | 80M | none and 25% | yes |
:::

::: {.slide title="SmolLM3: Six Checkpoints Read from Outside"}
[Trajectory]{.kicker}

Ends of three pretraining stages, two long-context stages (to 32K and to
64K) and the reasoning stage. Left: accuracies, with the six cloze tasks as
thin lines. Right: bits per byte. The traces are training data of the last
checkpoint.

@!continued-pretraining-smollm3[out=2]
:::

::: {.slide title="What Each Stage Moved"}
[Trajectory]{.kicker}

Changes between adjacent checkpoints, in points and in percent of the bits
per byte; "n.r." marks an interval that contains zero.

| transition | cloze | GSM8K 8-shot | GSM8K chat | bits per byte, general text |
|---|---|---|---|---|
| stage 1 → 2 (math 3% → 10%) | +1.3 | +22 | n.r. | under 1% on web and papers, book −3% |
| stage 2 → 3 (decay, math 13%) | +2.5 | +29 | n.r. | −2 to −7% |
| stage 3 → 32K window | n.r. | n.r. | +65: the format appears | under +0.5% |
| 32K → 64K window | n.r. | n.r. | +7 | under +0.3% |
| 64K → reasoning stage | −7.0 | +7 | n.r. | about +30% on web and papers, +70% on the book |
:::

::: {.slide title="A Budget Is Part of a Score"}
[Trajectory]{.kicker}

::: {.d2l-note .warn}
State the budget, the decoding and the treatment of cut replies, or a
comparison of reasoning models has not said what it measured. The changes
are paired differences, computed before rounding.
:::

| | before | after the reasoning stage | change |
|---|---|---|---|
| GSM8K chat, 4,096 tokens | 72% | 68% | −4, interval contains zero |
| replies cut at that budget | 7% | 30% | median reply 800 → 2,500 tokens |
| GSM8K chat, forced answers | 83% | 92% | +9 |
| MATH-500 chat, 8,192 tokens | 72% | 83% | +12 |
| MATH-500, 4-shot completion | 43% | 43% | none resolved |
| cloze mean | 68.8% | 61.8% | −7.0 |
:::

::: {.slide title="Calibration: Confidence or Knowledge"}
[Trajectory]{.kicker}

Loss is the surprise a model meets, entropy the surprise it expects. If the
entropy is below the loss, a higher temperature lowers the loss; if they
are equal, no temperature helps.

::: {.cols .vc}
::: {.col}
- **Before the stage:** entropy and loss agree on web text (2.17 nats) and
  on the book (1.71). Best temperature 1.
- **After:** 1.66 expected and 2.88 met on web text; 0.98 and 2.94 on the
  book. The best temperature, 1.25 and 1.5, takes back a quarter to a third
  of the rise.
- **Much of the rest is ranking:** the top prediction is right 46% of the
  time on web text, down from 52%.
- **On its training traces** the model is calibrated (0.71 and 0.70).
:::

::: {.col .fig}
@!continued-pretraining-smollm3-calibration[out=2]
:::
:::
:::

::: {.slide title="Check: Three Quick Questions"}
[Check]{.kicker}

1. In the model with one weight a run moves 30% of the way. Which fractions
   of the gain and of the forgetting does it have?
2. An arm with 20% replay trains for 100M tokens. With which point of a run
   without replay do you compare it at equal domain tokens, and what else
   differs there?
3. After fine-tuning, the loss of a model on web text is 2.9 nats, up from
   2.2, and its mean entropy there is 1.7. What do you compute before
   saying that it forgot?

::: {.d2l-note .fragment .fade-up}
**Answers.** (1) $\gamma = 2(0.3) - 0.09 = 0.51$ and $\phi = 0.09$. (2) With
its state at 80M tokens, where it is still in mid-decay at a higher rate
than the finished arm. (3) The temperature with the lowest loss and the
loss there, and the top-1 accuracy before and after: what the temperature
takes back was confidence, and a lower top-1 accuracy is lost ranking.
:::
:::

::: {.slide title="Summary: Choices of a Continued Run"}
[Takeaways]{.kicker}

| choice | what it does | measured here |
|---|---|---|
| warmup | softens the cold first steps | small scale: no bump with 10 steps, 0.94 nats in one step without |
| stored moments | remove the cold start | 0.6 nats at step 1 and 0.2 nats at the end |
| peak rate | more gain, more forgetting | 10 times the rate: gain 0.27 → 0.31, forgetting 0.05 → 0.21 |
| replay share | spares the directions in which the old loss is steep | 25%: 97% of the gain, 19% of the forgetting |
| stops and scorer | decide what a chat-marker leak costs | nothing here, 49 → 0 elsewhere |
| budget and decoding | decide what a reasoning score means | tie, +9 or +12 for the same two checkpoints |
:::
