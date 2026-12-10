# The Pretraining Data Path
:label:`sec_lm_data_path`

The GPT of :numref:`sec_gpt` took its data from one file. We read the file
into a long array, drew random offsets, and cut a window of 128 bytes at
each. Nobody recorded which windows the run had seen, and nobody needed to:
the run was over within a minute on one GPU, and had it died we would simply
have started it again.

A pretraining run cannot be so casual. Its corpus is a collection of
documents, about a hundred thousand of them even in the small corpus of this
chapter, and they range from a paragraph to the length of a short book. The
run lasts hours or days, so sooner or later it is interrupted and has to
continue where it stopped. And several GPUs share every batch. What can go
wrong between the tokens on disk and the batch that a training step sees?

Rather a lot, it turns out, and almost none of it raises an error. If the
documents are laid end to end, as we laid the text of that one file, a
document reads the text of the strangers before it. A restarted run repeats
some of its data and never reaches some of the windows it was meant to see.
Each of these runs trains all the same, and each reports a loss.

The remedy is one requirement, which this section turns into code and into
tests: *the batch at step $t$ is a function of the files, the seed and $t$,
and of nothing else.* It must not depend on how often the run was restarted
or on how many GPUs share the work. The requirement has a second half, which
concerns what is computed from the batch: neither the model's output for a
document nor the loss of the step may depend on how the batch was packed or
divided. A run with both properties can be repeated and resumed, two runs can
be compared on the same batches, and a batch that does harm can be named by
its step and removed.

We begin with two of the failures, in cases small enough to print. Then we
build the path in four parts: the windows that are cut from the token files
of :numref:`chap_lm_data`, attention within a window, the loss, and the
stream that delivers the windows and can be stopped at any step. Measurements
of what all this costs come last.

```{.python .input #data-path-imports}
%%tab pytorch
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

```{.python .input #data-path-the-pretraining-data-path-1}
%%tab pytorch
import collections
```

## Two Silent Failures

Documents of unequal length can be put into rows of equal length in two ways.
*Padding* gives every document a row of its own and fills the rest of the row
with a pad token. *Packing* writes the documents one after another, each
closed by an end-of-text token (EOS), and cuts the resulting stream into
windows of $T$ tokens. Packing wastes no position, and pretraining pipelines
usually pack. It also puts unrelated documents into one window, where causal
attention lets each token read everything to its left. A page on beekeeping
gets to consult the end of a page on tax law.

At inference a document stands alone, so packing makes training differ from
use. We know the remedy from :numref:`subsec_composing-masks`: a *document
mask*, which lets a query see a key only if the key is not later than the
query (the causal rule) and belongs to the same document. The next cell packs
three documents of 5, 4 and 3 tokens into a window of 12. It prints the mask,
with queries as rows, keys as columns and a `1` for every allowed pair. Then
it hands the window to a small, untrained model, the `PackedGPT` that we
build below, which accepts the document index and the position of every token
along with the tokens. The cell compares the logits of the second document in
the window with its logits when it is the model's only input. If the mask
works, the two agree up to rounding.

```{.python .input #data-path-opening-leak}
%%tab pytorch
torch.manual_seed(0)
vocab, lengths = 128, torch.tensor([5, 4, 3])  # three documents, one window
T = int(lengths.sum())
model = d2l.PackedGPT(vocab, num_hiddens=64, num_heads=4, num_kv_heads=2,
                      num_blks=2, max_len=T, backend='sdpa').eval()
X = torch.randint(1, vocab, (1, T))
X[0, lengths.cumsum(0) - 1] = 0  # each document ends in EOS (id 0)
doc = torch.repeat_interleave(torch.arange(len(lengths)), lengths)
same = doc[:, None] == doc[None, :]  # query and key in the same document
causal = torch.ones(T, T, dtype=torch.bool).tril()
print('\n'.join(''.join('1' if m else '.' for m in row)
                for row in same & causal))
pos = torch.cat([torch.arange(n) for n in lengths.tolist()])
doc2 = slice(int(lengths[0]), int(lengths[:2].sum()))  # second document
with torch.no_grad():
    alone = model(X[:, doc2])
    masked = model(X, d2l.PackCtx(doc[None], pos[None]))[:, doc2]
    unmasked = model(X)[:, doc2]  # causal attention across the window
for name, logits in (('masked:  ', masked), ('unmasked:', unmasked)):
    print(f'max |logit change| of doc 2, {name} '
          f'{(logits - alone).abs().max():.1e}')
```

The mask consists of three triangles, one per document. With it, the logits
of the second document agree with its logits alone to about $10^{-7}$, the
rounding error of fp32. Without it they move by about 0.3, in a model that
has not learned anything yet. This is no rounding matter: a logit that rises
by 0.3 multiplies the odds of its token by $e^{0.3} \approx 1.35$. The
document mask is therefore a matter of correctness, and we will test it the
way correctness is tested, with an equality.

The second failure needs no model. A run shuffles its windows with a seeded
permutation and consumes the permutation batch by batch. At step 40 the
process dies. The restart script, like many of its kind, draws a new shuffle
with a new seed and carries on at step 40 of *that* permutation.

The cell plays this through for 10,000 windows in batches of 64 and looks at
the ten steps after the crash. How many of the batches are those that the
uninterrupted run would have used, and how many of their 640 windows had the
run already seen? The second number we can predict. By step 40 the run has
consumed 2,560 of the 10,000 windows, so every window that a fresh shuffle
draws has been seen before with a probability of about one quarter. We expect
some 160 repeats among the 640.

```{.python .input #data-path-opening-restart}
%%tab pytorch
r = d2l.reseeded_restart_overlap(n_seq=10_000, batch=64, crash_step=40,
                                 steps=50)
print(f're-seeded restart: {r.naive_match} of {r.steps} later batches as '
      f'planned, {r.naive_seen} of {r.windows} windows repeated')
print(f'stateless cursor: {r.stateless_match} of {r.steps} later batches as '
      f'planned, {r.stateless_seen} repeated')
```

Not one of the ten batches is the batch that was planned, and 177 of the 640
windows are repeats, close to the predicted quarter (Exercise
:exref:`ex_lm_data_path-restart-count` asks how close). The second line of
the output belongs to the remedy, a stream that computes each batch from the
step number: all ten batches are as planned, and nothing is repeated.

We can now say what we ask of a data path. :numref:`tab_lm_pdp_exactness`
distinguishes three levels.

:Three levels of exactness for a training run.
:label:`tab_lm_pdp_exactness`

| Level | Guarantee | Provided by |
|---|---|---|
| Same data | the same tokens in the same order on disk | token files with a hash per file (:numref:`subsec_lm_tok_reference`) |
| Same batches | the batch at step $t$ depends on the files, the seed and $t$ only, and its loss does not depend on how the batch is packed or divided | this section |
| Same arithmetic | the same bits in every weight after every step | deterministic kernels (:numref:`subsec_deterministic_arithmetic`), at a cost in speed |

The first level was reached in :numref:`chap_lm_data`, and the second is the
work of this section. The third is more than a data path can give. Seeds fix
which numbers a run draws, not the order in which a GPU kernel adds them
(:numref:`sec_repro`), so two runs on identical batches can still differ in
their last bits. A reproducible dataset does not make a reproducible run.

## Packing with Document Masks

Packing takes three decisions: what is read from disk, how a token learns
which document it belongs to, and how attention is told. We take them in
this order and then count what packing does to the documents.

### The Corpus as Shards

Nothing is new on disk. The data path reads the token files that
:numref:`subsec_lm_tok_reference` wrote: every document was tokenized once,
with the reference tokenizer of 32,768 pieces, and stored as its token ids
followed by one EOS, which has id 0. A *shard* is one file of consecutive
documents, a flat array of ids. Beside it lie an index of where each document
starts and a manifest with a SHA-256 hash of every file. The ids are stored
as `uint16`, since sixteen bits suffice for this vocabulary. One detail of
the format is worth remembering: a vocabulary of more than 65,536 pieces
would wrap around in `uint16` without complaint, which is why the format
switches to `uint32` there.

Training never touches text. Extraction, filtering and tokenization were done
once, and what remains at training time is the copying of integers. Even the
reading is left to the operating system. The files are opened as a *memory
map*: the process indexes a file as if it were an array, and the system
fetches only the pages that are touched. This is why the data path will turn
out to be cheap. Production pipelines often leave this part to a library such
as Hugging Face `datasets` in streaming mode or `torchdata`. We write it
ourselves, because it is short and because every decision in it matters
below.

The cell loads the training shard and the validation shard and prints their
sizes.

```{.python .input #data-path-shards}
%%tab pytorch
train, val = d2l.reference_shards('100m'), d2l.reference_shards('val')
for name, shards in (('train', train), ('val', val)):
    print(f'{name}: {shards.n_tokens:,} tokens in {shards.n_docs:,} '
          f'documents ({shards.n_shards} shard, {shards.dtype.name})')
ell = np.diff(train.offsets(0))  # document lengths, EOS included
print(f'mean document length: {ell.mean():.0f} tokens '
      f'(median {np.median(ell):.0f})')
```

The training set is one shard of 100 million tokens in 95,793 documents. The
validation set holds 8.4 million tokens of documents that do not occur in
training. The mean document has 1,044 tokens and the median only 628, so a
minority of long documents holds a large part of the tokens. We will meet
this long tail again when we count the documents that a window cuts.

### Document Ids and Positions

The mask must know, for every token of a window, which document the token
belongs to. The position encoding is told how far into its document the token
is; whether it needs to be told is a question that we settle below. Both
quantities can be read off the EOS tokens, once the conventions of
:numref:`tab_lm_pdp_conventions` are fixed. They look pedantic. Each of them
prevents a mistake that would never announce itself.

:Conventions for packed windows.
:label:`tab_lm_pdp_conventions`

| Question | Convention | Reason |
|---|---|---|
| Which document owns an EOS? | the document that it ends | the model must learn where documents end, so the EOS is a target like any other token |
| What is predicted from an EOS? | nothing: the target at that position is ignored | the next token begins an unrelated document, and nothing in view predicts it |
| Where do positions start? | at 0 at every document start and at the start of every window | a document then has the same positions in a window as alone, which a learned position table needs and RoPE does not (shown below); a document that a window boundary cut continues as a fragment with positions of its own |
| What if a page contains the name of the EOS token as text? | it is encoded as ordinary text (:numref:`subsec_lm_tok_reference`) | id 0 occurs only where a document ends |

`doc_ids_from_eos` computes both quantities in a few vectorized lines. The
document index of a token is the number of EOS tokens strictly before it: a
cumulative sum of the EOS indicator, from which the token's own indicator is
subtracted. A document starts wherever this index differs from that of the
token to the left. The position of a token is its index in the window minus
the index at which its document starts, and a running maximum over the start
indices carries the latest start forward to every token.

```{.python .input #data-path-doc-ids}
%%tab pytorch
#@save
def doc_ids_from_eos(tokens, eos_id=0):
    """Document index and position within the document of every token of a
    packed window (last axis); an EOS belongs to the document it ends."""
    is_eos = (tokens == eos_id).int()
    doc_ids = torch.cumsum(is_eos, -1) - is_eos   # EOS strictly before t
    t = torch.arange(tokens.shape[-1], device=tokens.device).expand_as(tokens)
    starts = torch.where(doc_ids != F.pad(doc_ids, (1, 0))[..., :-1], t, 0)
    first = torch.cummax(starts, -1).values       # where t's document starts
    return doc_ids.to(tokens.dtype), (t - first).to(tokens.dtype)
```

A test window of seven tokens covers the cases that go wrong.

```{.python .input #data-path-doc-ids-fixture}
%%tab pytorch
doc_ids, pos_ids = doc_ids_from_eos(torch.tensor([5, 6, 0, 7, 0, 0, 8]))
print('doc_ids:', doc_ids.tolist())
print('pos_ids:', pos_ids.tolist())
```

The window holds four documents: `5 6 EOS`, then `7 EOS`, then a document
that consists of its EOS alone, then the beginning of a fourth. Two adjacent
EOS tokens are the case that off-by-one errors get wrong. Here the empty
document receives an index of its own and position 0, as it should.

### Packed Attention

With `doc_ids` in hand the mask is one line: query $i$ may see key $j$ if
both carry the same document index and $j \leq i$.
:numref:`subsec_composing-masks` built this mask for six tokens. What is new
is that we need it for every window of a run that lasts hours, so the form
in which the mask reaches the attention kernel matters. `PackedAttention`
offers three forms and calls them backends.

- `'sdpa'` builds the boolean mask in full, $T \times T$ entries per window,
  and passes it to scaled dot-product attention. It runs on any device, and
  the checks on the CPU below use it.
- `'flex'` passes the rule itself, the function `doc_mask_mod`, to
  FlexAttention :cite:`Dong.Feng.Guessous.ea.2025`. As
  :numref:`sec_windowed-linear-attention` showed, FlexAttention evaluates
  such a rule into a *block mask*, which records which $128 \times 128$
  tiles of the score matrix contain an allowed pair, and its kernel skips
  the other tiles.
- `'math'` computes the scores explicitly. It exists for a later experiment
  that changes the scores before the softmax, and it can be forgotten until
  then.

Of the three, `'flex'` is the one that a training run on a GPU uses. `'sdpa'`
is there because a mask that is written out in full is easy to check, and a
rule about correctness should have one form that anybody can inspect.

The class inherits everything else from the `Qwen3Attention` of
:numref:`sec_lm_d2l_checkpoint`, its rotary position encoding (RoPE)
included. Its one new argument is `ctx`, the pair of `doc_ids` and `pos_ids`,
and given none the class behaves like its parent. FlexAttention is compiled
for the shapes that it is given. A pretraining stream delivers the same
shapes at every step, so this happens once.

```{.python .input #data-path-packed-attention}
%%tab pytorch
#@save
PackCtx = collections.namedtuple('PackCtx', ['doc_ids', 'pos_ids'])

#@save
def doc_mask_mod(doc_ids):
    """FlexAttention's mask predicate for packed windows."""
    return lambda b, h, q, k: (doc_ids[b, q] == doc_ids[b, k]) & (k <= q)

#@save
class PackedAttention(d2l.Qwen3Attention):
    """Qwen3Attention for packed windows: given ctx (a PackCtx), a query sees
    the earlier keys of its own document only. Backends: 'sdpa' (boolean
    mask), 'flex' (FlexAttention block mask, CUDA), 'math' (explicit scores,
    needed for an attention-logit softcap); 'auto' picks flex on CUDA."""
    def __init__(self, num_hiddens, num_heads, num_kv_heads, *,
                 backend='auto', softcap=None, **kwargs):
        super().__init__(num_hiddens, num_heads, num_kv_heads, **kwargs)
        self.backend, self.softcap = backend, softcap

    def forward(self, X, keys=None, values=None, mask=None, tables=None,
                ctx=None):
        backend = d2l._attn_backend(self, X, ctx)
        if backend == 'causal':  # one document per row: Qwen3Attention
            return super().forward(X, keys, values, mask, tables)
        if mask is None:  # PackedGPT builds the mask once for all blocks
            mask = d2l._doc_mask(ctx, backend, X.shape[1], X.device)
        q, k, v = self.qkv(X, tables=tables)
        gqa = self.num_kv_heads < self.num_heads
        if backend == 'flex':
            Y = d2l._flex_attention()(q, k, v, block_mask=mask,
                                      enable_gqa=gqa)
        elif backend == 'sdpa':
            Y = F.scaled_dot_product_attention(q, k, v, attn_mask=mask,
                                               enable_gqa=gqa)
        else:
            Y = d2l._math_attention(q, k, v, mask, self.softcap)
        return self.W_o(Y.transpose(1, 2).flatten(2))
```

The model is `Qwen3GPT` with two additions. The positions that enter RoPE are
the per-document positions `pos_ids`, and the mask is built once per forward
pass and shared by all blocks. For one check below, the model can replace
RoPE by a learned table of absolute positions, indexed by `pos_ids`.

```{.python .input #data-path-packed-gpt}
%%tab pytorch
#@save
class PackedGPT(d2l.Qwen3GPT):
    """Qwen3GPT for pretraining on packed windows: forward(X, ctx) with
    per-document positions and the document mask, and the final hidden
    states for a chunked loss (return_hidden=True)."""
    def __init__(self, vocab_size, num_hiddens, num_heads, num_kv_heads,
                 num_blks, *, pos='rope', backend='auto', softcap=None,
                 qk_norm=False, rope_theta=1e4, max_len=4096, **kwargs):
        self.packed_options = dict(rope=pos == 'rope', backend=backend,
                                   softcap=softcap)
        super().__init__(vocab_size, num_hiddens, num_heads, num_kv_heads,
                         num_blks, qk_norm=qk_norm, rope_theta=rope_theta,
                         max_len=max_len, **kwargs)
        self.pos = pos
        if pos == 'learned':  # an absolute table, indexed by pos_ids
            self.pos_emb = nn.Embedding(max_len, num_hiddens)
            nn.init.normal_(self.pos_emb.weight, std=0.02)

    def CausalAttention(self, d, H, *, bias, rope, num_kv_heads):
        return PackedAttention(d, H, num_kv_heads, bias=bias,
                               **self.attn_options, **self.packed_options)

    def forward(self, X, ctx=None, return_hidden=False, logits_to_keep=None):
        pos = (ctx.pos_ids if ctx is not None
               else torch.arange(X.shape[1], device=X.device))
        H, tables = self.token_emb(X), None
        if self.pos == 'learned':
            H = H + self.pos_emb(pos.long())
        else:  # RoPE angles of each token's position within its document
            tables = d2l._packed_rope_tables(self, pos)
        mask = d2l._packed_mask(self, ctx, X)  # once for every block
        for blk in self.blks:
            H = blk(H, mask, tables=tables, ctx=ctx)
        if logits_to_keep is not None:
            H = H[:, -logits_to_keep:]
        H = self.norm(H)
        W = self.lm_head.weight if hasattr(self, 'lm_head') else \
            self.token_emb.weight
        return (H, W) if return_hidden else F.linear(H, W)
```

Now we can test the claim of the first cell properly. Two documents of 5 and
9 tokens share a window, and we compare each document's logits in the window
with its logits alone, in five settings: RoPE or a learned table, positions
that restart at each document or run through the window, mask on or off. One
entry deserves a prediction. With RoPE and the mask, does it matter whether
the positions restart? Let us argue it out before we run the cell.

**Proposition.** *In a model with rotary positions and the document mask,
every token of a packed window has the same state at every layer as when its
document is the model's only input, whether or not the positions restart at
each document.*

**Proof.** We proceed by induction over the layers. At the input the claim
holds because the embedding depends on the token only, and RoPE adds nothing
to the embeddings.

Suppose now that the claim holds below some block. The block's attention
gives token $i$ a weighted sum over the keys that the mask allows. These are
the earlier tokens of its own document, the same keys as when the document is
alone. The score of a pair depends on the states of $i$ and $j$, which agree
by assumption, and through RoPE on the difference of the two positions
(:numref:`subsec_pos-rope`). A difference does not change when both positions
are shifted by the same amount, so it does not care where the counting began.
The normalizations and the feed-forward layer act on each token separately.
Hence the states agree above the block as well. $\blacksquare$

The proof also shows where a learned table differs. It adds a vector for the
absolute position to the embedding, so the base case fails unless the
positions restart.

```{.python .input #data-path-packed-equals-alone}
%%tab pytorch
vocab, lengths = 128, torch.tensor([5, 9])  # two documents, one window
T, n_1 = int(lengths.sum()), int(lengths[0])
torch.manual_seed(0)
X = torch.randint(1, vocab, (1, T))
X[0, lengths.cumsum(0) - 1] = 0  # EOS ends each document
doc_ids = torch.repeat_interleave(torch.arange(2), lengths)[None]
reset = torch.cat([torch.arange(n) for n in lengths.tolist()])[None]
no_reset = torch.arange(T)[None]
settings = {  # name: (position scheme, pos_ids, document mask)
    'RoPE, reset': ('rope', reset, True),
    'RoPE, no reset': ('rope', no_reset, True),
    'RoPE, unmasked': ('rope', no_reset, False),
    'learned, reset': ('learned', reset, True),
    'learned, no reset': ('learned', no_reset, True)}
delta = {}
for name, (pos, pos_ids, masked) in settings.items():
    torch.manual_seed(0)
    net = PackedGPT(vocab, num_hiddens=64, num_heads=4, num_kv_heads=2,
                    num_blks=2, max_len=T, pos=pos, backend='sdpa').eval()
    one_doc = torch.zeros_like(doc_ids)  # unmasked: one document
    ctx = PackCtx(doc_ids if masked else one_doc, pos_ids)
    with torch.no_grad():
        alone = torch.cat([net(X[:, :n_1]), net(X[:, n_1:])], 1)
        delta[name] = (net(X, ctx) - alone).abs().max().item()
print(f'{"setting":<18} max |Δ|')
for name, value in delta.items():
    print(f'{name:<18} {value:.1e}')
exact = ('RoPE, reset', 'RoPE, no reset', 'learned, reset')
assert max(delta[k] for k in exact) <= 1e-5
assert min(delta['RoPE, unmasked'], delta['learned, no reset']) >= 1e-3
```

The output agrees with the argument row by row. With RoPE and the mask, the
logits equal the alone logits to rounding, with and without the restart.
Without the mask they move by about 0.3. The learned table passes with the
restart and fails by about 0.5 without it. The stream delivers per-document
positions in every case: they cost nothing to compute, and they make one and
the same batch correct for both kinds of model.

### Documents Cut by a Window Boundary

One cost of packing is beyond the reach of the mask. The grid of windows
knows nothing about documents, so a window boundary falls into the middle of
most of them. The part of a document after the boundary opens the next window
as a fragment, and its first tokens are predicted from almost no context,
although the document had plenty to offer. How many tokens live in documents
that are cut?

Consider a document of $m$ tokens, its EOS included. It is cut if a boundary
falls into one of the $m - 1$ gaps between its consecutive tokens, and
boundaries are $T$ tokens apart. Assume that the place where the document
starts is uniformly distributed relative to the grid. This looks bold, and we
will test it. A boundary then falls into one of the gaps with probability
$(m - 1)/T$, or with certainty once $m - 1 \geq T$. Counting every document
by its tokens, the share of tokens in cut documents is

$$
f_{\textrm{cut}}(T) = \frac{\mathbb{E}\left[m \min\left(1, \frac{m - 1}{T}\right)\right]}{\mathbb{E}[m]},
$$
:eqlabel:`eq_lm_pdp_cut`

where the expectations run over the documents of the corpus. Long documents
enter twice, once because they are more likely to be cut and once because
they hold more tokens. A document of 513 tokens in a window of 1,024 is cut
half of the time, and a document of 2,000 tokens always. Note that the
formula needs the histogram of the lengths and nothing else. The cell
evaluates it for six window lengths, counts the cut documents on the actual
grid of the training shard, and plots the histogram on a logarithmic axis.

```{.python .input #data-path-window-cuts}
%%tab pytorch
offsets = train.offsets(0).astype(np.int64)  # the stream the run packs
ell, starts = np.diff(offsets), offsets[:-1]  # document lengths and starts
print(f'{"T":>5} {"predicted":>10} {"measured":>9}')
for T in (256, 512, 1024, 2048, 4096, 8192):
    predicted = (ell * np.minimum(1, (ell - 1) / T)).sum() / ell.sum()
    cut = starts // T != (starts + ell - 1) // T  # a window boundary inside
    print(f'{T:>5} {predicted:>10.3f} {ell[cut].sum() / ell.sum():>9.3f}')
edges = np.logspace(np.log10(ell.min()), np.log10(ell.max()), 40)
counts, _ = np.histogram(ell, edges)
d2l.plot(np.sqrt(edges[:-1] * edges[1:]), [counts],
         'document length (tokens)', 'documents', xscale='log')
```

Prediction and count agree to within 0.001 at every length, so the uniform
start was a safe assumption. At a window of 1,024 tokens, 86% of all tokens
belong to a document that some boundary cuts. At 4,096 it is still half and
at 8,192 a third, which is the work of the long tail to the right of the
histogram's peak near 600 tokens.

A cut is not an error. Every prediction in a fragment is a valid prediction,
only from a shorter context. What the number measures is how much of the
corpus the model never sees in one piece, and at the window lengths of small
models this is most of it.

Not every cut is forced, however. A document that is longer than the window
must be cut somewhere, whatever we do. A document that would have fitted into
a window is cut only because the grid happened to fall on it, and the tokens
behind the boundary are then predicted from less context than the window had
room for. What this costs in loss we do not measure here. The remedy for cuts
of the second kind is to fit whole documents into windows as parcels are
fitted into boxes and to cut only those that are longer than a window, at the
cost of some padding :cite:`Ding.Wang.Paolini.ea.2024` (Exercise
:exref:`ex_lm_data_path-cuts`). We keep the plain grid. It is the common
practice, and it makes a window a function of its index alone, which the
stream below depends on.

## The Token-Weighted Loss

The loss in :numref:`sec_gpt` was the mean cross-entropy over all positions
of a batch. Two things have changed since. Some targets are now ignored, so
the number of valid targets differs from window to window. And an optimizer
step no longer sees its batch in one piece: gradient accumulation divides it
into micro-batches that are processed one after another
(:numref:`subsec_mp-accumulation`), and several GPUs divide it among
themselves.

In our packed windows the pieces of a step differ little in size: a window
loses one target for every EOS in it, and the mean document has about a
thousand tokens. But the same loss function will meet pieces whose counts
differ by large factors, such as padded rows, or rows in which a prompt is
ignored and only the answer is a target. So we settle the rule now, where it
costs nothing.

What the loss of a step should be is not in doubt. It is the sum of the
losses of all valid targets of the step, divided by their number $n$, so that
every target has the weight $1/n$ however the step was divided. Suppose that
micro-batch $k$ has $n_k$ valid targets with mean loss $\bar\ell_k$. The
*token-weighted loss* is

$$
\ell = \frac{\sum_k n_k \bar\ell_k}{\sum_k n_k}
= \frac{\mathbb{E}_k[n_k \bar\ell_k]}{\bar n}
\quad \textrm{with} \quad \bar n = \mathbb{E}_k[n_k].
$$

Here $\mathbb{E}_k$ stands for a plain average over the micro-batches of one
step. Nothing is random: the second form only divides the numerator and the
denominator by the number of micro-batches, and we will need it in a moment.

The convenient alternative lets each micro-batch report its own mean and
averages the reports, $\tilde\ell = \mathbb{E}_k[\bar\ell_k]$. This is the
recipe of :numref:`subsec_mp-accumulation`, and it is correct when all
$n_k$ are equal. How far apart are the two otherwise? The weights
$w_k = n_k/\bar n$ average to one, and $\ell = \mathbb{E}_k[w_k \bar\ell_k]$.
The mean of a product is the product of the means plus the covariance, so

$$
\tilde\ell - \ell = -\textrm{Cov}_k\left(\frac{n_k}{\bar n}, \bar\ell_k\right).
$$
:eqlabel:`eq_lm_pdp_cov`

The two losses differ by the covariance between the size of a micro-batch and
its mean loss. They agree when all micro-batches have the same size, or when
size and loss are uncorrelated over the micro-batches of the step. When the
small micro-batches are the hard ones, the covariance is negative and the
mean of means comes out too high. A small case shows by how much. One
micro-batch has 1,024 targets at a mean loss of 3.0 and another has 300
targets at 4.0. The token-weighted loss is
$(1{,}024 \cdot 3.0 + 300 \cdot 4.0)/1{,}324 = 3.23$, and the mean of means
is 3.50. The mean of means has given each of the 300 tokens 3.4 times the
weight of each of the 1,024, in the loss and equally in the gradient.

In code, `token_weighted_loss` returns the summed negative log-likelihood and
the number of valid targets separately and leaves the division to the caller,
who alone knows the count of the whole step. Targets with the value $-100$
are ignored. The stream writes this value into the target that *follows*
every EOS, the first token of the next document, while the EOS itself remains
a target (:numref:`tab_lm_pdp_conventions`). A data path that masks attention
and forgets this target asks the model to guess the first word of one web
page from the last position of another. The other two functions compute the
same loss in pieces, and we come to them after the check of the weighting.
They also accept a penalty on the squared log-normalizer of the logits, the
$z$-loss of :numref:`sec_practice`, which nothing in this section switches
on.

```{.python .input #data-path-losses}
%%tab pytorch
#@save
def token_weighted_loss(logits, labels, ignore_index=-100):
    """Summed next-token NLL over the valid targets (fp32) and their count."""
    logits = logits.flatten(0, -2)
    sum_nll = F.cross_entropy(logits.to(torch.promote_types(
        logits.dtype, torch.float32)), labels.flatten(),
        ignore_index=ignore_index, reduction='sum')
    return sum_nll, (labels != ignore_index).sum()

#@save
def lm_loss_terms(h, W, y, ignore_index=-100):
    """Summed NLL and summed logsumexp^2 over the valid targets y, from the
    fp32 logits of hidden states h under output weights W."""
    logits = F.linear(h, W)
    logits = logits.to(torch.promote_types(logits.dtype, torch.float32))
    lse, valid = torch.logsumexp(logits, -1), y != ignore_index
    nll = lse - logits.gather(-1, y.clamp(min=0)[:, None])[:, 0]
    return torch.stack([torch.where(valid, nll, 0.0).sum(),
                        torch.where(valid, lse ** 2, 0.0).sum()])

#@save
def chunked_lm_loss(hidden, weight, labels, chunk=8192, z_loss=0.0,
                    ignore_index=-100):
    """token_weighted_loss(F.linear(hidden, weight), labels), chunk
    positions at a time: each chunk's logits are recomputed in the backward
    pass instead of stored. z_loss adds z_loss * logsumexp^2 per valid
    target (the z-loss of a pretraining run)."""
    H, y = hidden.flatten(0, -2), labels.flatten()
    nll, z = sum(torch.utils.checkpoint.checkpoint(
        lm_loss_terms, H[i:i + chunk], weight, y[i:i + chunk], ignore_index,
        use_reentrant=False) for i in range(0, len(y), chunk))
    return nll + z_loss * z, (y != ignore_index).sum()
```

The next cell first evaluates the small case. It then checks the general
statement on eight micro-batches of unequal size with random logits, in fp64
so that rounding does not blur the comparison. Sums accumulated over the
micro-batches are compared with a single pass over all tokens, and the mean
of means with the prediction of :eqref:`eq_lm_pdp_cov`.

```{.python .input #data-path-token-weighting}
%%tab pytorch
n_k, ell_k = torch.tensor([1024., 300.]), torch.tensor([3.0, 4.0])
print(f'two batches: token-weighted {(n_k * ell_k).sum() / n_k.sum():.2f}, '
      f'mean of means {ell_k.mean():.2f}')
vocab = 128
torch.manual_seed(0)
counts = [1024, 900, 512, 1024, 300, 1000, 700, 1024]  # valid targets
batches = [(torch.randn(n, vocab, dtype=torch.float64),  # fp64: exact checks
            torch.randint(0, vocab, (n,))) for n in counts]
N = sum(counts)
sums = [token_weighted_loss(Z, y)[0] for Z, y in batches]
single = token_weighted_loss(torch.cat([Z for Z, _ in batches]),
                             torch.cat([y for _, y in batches]))[0] / N
accumulated = sum(sums) / N
ell_k = torch.stack(sums) / torch.tensor(counts)  # mean loss per batch
w = torch.tensor(counts, dtype=torch.float64) / (N / len(counts))  # n/n̄
cov = ((w - 1) * (ell_k - ell_k.mean())).mean()
print(f'eight batches: accumulated − single pass = {accumulated - single:.1e}')
print(f'mean of means − single pass = {ell_k.mean() - single:.4f}')
print(f'predicted −Cov(n/n̄, l̄) = {-cov:.4f}')
assert abs(accumulated - single) <= 1e-6
assert abs(ell_k.mean() - single + cov) <= 1e-6
```

Accumulating the sums and dividing once by the global count reproduces the
single pass to the last bits of fp64. The mean of means is off by 0.006 nats,
and the covariance predicts this gap in every printed digit. The gap is small
here because the logits are random, so that size and loss are related by
chance only. In the small case, where the short micro-batch was the hard one,
it was 0.27.

The second concern is memory. The logits of a micro-batch form a matrix with
one row per position and one column per piece of the vocabulary. For 8
windows of 1,024 tokens and 32,768 pieces this is
$8 \cdot 1{,}024 \cdot 32{,}768 \cdot 4$ bytes, or 1 GiB in fp32. That is
about 85 times the hidden states of a layer of width 384, the width of the
small model that we train below, and backpropagation holds several such
matrices at once.

`chunked_lm_loss` applies activation checkpointing
(:numref:`subsec_mp-checkpointing`), which stores little in the forward pass
and recomputes in the backward pass, to the output layer alone. For this
purpose `PackedGPT` can return its final hidden states and the output matrix
in place of the logits (`return_hidden=True`). The function computes the
logits of `chunk` positions at a time, keeps two sums per chunk
(`lm_loss_terms`) and discards the logits, which the backward pass computes a
second time. The cell measures the peak memory of both ways at the sizes
above, counted above the memory of the inputs, and compares the losses and
the gradients.

```{.python .input #data-path-chunked-memory}
%%tab pytorch
B, T, d, vocab = 8, 1024, 384, 32768  # t1 widths, the R2 vocabulary
if torch.cuda.is_available():
    torch.manual_seed(0)
    h = torch.randn(B, T, d, device='cuda', requires_grad=True)
    W = (0.02 * torch.randn(vocab, d, device='cuda')).requires_grad_()
    y = torch.randint(0, vocab, (B, T), device='cuda')
    losses = {  # the mean NLL, computed both ways
        'full logits': lambda: F.cross_entropy(F.linear(h, W).flatten(0, 1),
                                               y.flatten()),
        'chunked (1,024 positions)': lambda: chunked_lm_loss(
            h, W, y, chunk=1024)[0] / y.numel()}
    kept = {}

    def forward_backward(name):  # keeps the loss and gradients to compare
        loss = losses[name]()
        kept[name] = (loss.detach(), torch.autograd.grad(loss, (h, W)))
    for name in losses:  # memory above the inputs, forward and backward
        gib = d2l.peak_memory(forward_backward, name) / 2**30
        print(f'{name}: {gib:.1f} GiB peak')
    (l_full, g_full), (l_chunk, g_chunk) = kept.values()
    grad_gap = max((a - b).abs().max() for a, b in zip(g_full, g_chunk))
    print(f'max |Δ| loss / grad: {(l_full - l_chunk).abs():.1e} / '
          f'{grad_gap:.1e}')
else:
    print(f'GPU not available; the full logits alone take '
          f'{B * T * vocab * 4 / 2**30:.1f} GiB (B·T·V·4 bytes)')
```

The full logits need about 3 GiB at the peak and the chunked loss about
0.7 GiB, for the same loss and the same gradient up to the rounding of fp32.
The cost is one more pass through the output layer per step. At a window of
4,096 tokens, every row of a batch adds half a gibibyte per copy of the
logits, and the chunked loss is what keeps the output layer from setting the
limit on the batch.

## A Resumable Stream

We return to the run that died at step 40. Its restart failed because the
order of the run was kept in the wrong place: in a random number generator,
inside the process that died. The repair is to keep the order nowhere and to
compute every batch from the step number.

The construction is simple, almost embarrassingly so. Number the windows of
the corpus from 0. Window $i$ consists of the tokens from $iT$ to
$(i + 1)T$, one more than $T$ because the targets are the inputs shifted by
one. Draw one permutation of the window indices from a generator that is
seeded with the pair of seed and epoch. When the permutation is used up, the
epoch advances and a new permutation is drawn.

A step consumes one slice of the permutation. The *global batch* of step $t$,
the $G$ windows that all GPUs together process in this step, consists of
entries $tG$ to $(t + 1)G - 1$. If several processes share the work, each has
a *rank* $r = 0, 1, \ldots$, and the code calls their number the *world
size*. The process of rank $r$ takes every entry whose place in the slice is
$r$ modulo the world size. For $G = 4$ and two ranks, step 0 uses the first
four entries of the permutation: rank 0 receives the first and the third,
rank 1 the second and the fourth.

Nothing in this recipe remembers anything, and so the stream can do three
things that the restart script could not. It *resumes*: a new process that is
told how many batches were consumed produces the batches that the old process
would have produced. It is *elastic*: the global batch of a step does not
depend on the world size, only its division among the ranks does, so a run
may continue on one, two or four GPUs and still train on the same windows at
every step. And it can *skip*. A batch that turns out to do harm, the case
that :numref:`sec_practice` treats by rewinding to a checkpoint and leaving
out the offending batches, is removed by its step number. The later steps
move up by one and nothing else changes.

The state of the stream is one integer, the number of batches consumed.
`state_dict` saves it together with the seed, the epoch and the list of
skipped steps. It also saves three values that must not change between saving
and loading: the window length, the global batch and a *layout hash*,
computed from the file hashes of the manifest. With another tokenization or
another window the same step number would name other tokens, and
`load_state_dict` refuses to continue.

The `d2l.DataModule` classes of earlier chapters wrap PyTorch's `DataLoader`,
which was built for worker processes that decode and augment examples in
parallel. Its position sits in iterators and generators, one per worker, and
:numref:`sec_repro` showed how easily workers end up with copies of one
generator. Token files need no decoding, so `PackedStream` does without
workers and takes the place of the `DataModule` for pretraining.

```{.python .input #data-path-packed-stream}
%%tab pytorch
#@save
class PackedStream:
    """Windows of seq_len + 1 tokens at offsets i * seq_len of a shard set.
    Step s takes slice s of a permutation seeded by (seed, epoch), with the
    steps in skip removed; rank r takes every world-th window of it.
    Targets after an EOS are -100."""
    def __init__(self, shards, seq_len, global_batch, seed=0, rank=0, world=1,
                 epoch=0, skip=()):
        self.shards, self.seq_len, self.global_batch = (shards, seq_len,
                                                        global_batch)
        self.seed, self.rank, self.world, self.epoch = seed, rank, world, epoch
        self.skipped = tuple(sorted(set(skip)))
        self.n_seq = (shards.n_tokens - 1) // seq_len
        self.steps_per_epoch = self.n_seq // global_batch
        self.layout_hash, self.step = d2l._layout_hash(shards), 0

    def batch(self, step):
        idx = d2l._window_indices(self, step)  # step's permutation slice
        W = torch.from_numpy(d2l._windows(self, idx[self.rank::self.world]))
        X, Y = W[:, :-1].contiguous(), W[:, 1:].clone()
        Y[X == self.shards.eos_id] = -100  # the next token starts a document
        doc_ids, pos_ids = doc_ids_from_eos(X.int(), self.shards.eos_id)
        return dict(input_ids=X, labels=Y, doc_ids=doc_ids, pos_ids=pos_ids)

    def __iter__(self):  # the cursor: step counts the batches consumed
        while True:
            self.step += 1
            yield self.batch(self.step - 1)

    def state_dict(self):
        return dict(version=1, seed=self.seed, epoch=self.epoch,
                    step=self.step, skip=list(self.skipped),
                    layout_hash=self.layout_hash, seq_len=self.seq_len,
                    global_batch=self.global_batch)

    def load_state_dict(self, state):
        for key in ('layout_hash', 'seq_len', 'global_batch'):
            if state[key] != getattr(self, key):
                raise ValueError(f'{key} {getattr(self, key)} != '
                                 f'{state[key]}')
        self.seed, self.epoch, self.step = (state['seed'], state['epoch'],
                                            state['step'])
        self.skipped = tuple(state['skip'])
```

The method `batch` is the whole data path in six lines: the slice of the
permutation, the windows read from the shard, the targets shifted by one with
$-100$ after every EOS, and the document indices and positions. The next cell
checks the three promises and the layout hash on the training shard, with
windows of 1,024 tokens and a global batch of 64. The stream that resumes at
step 37 was created with the wrong seed, on purpose, and the last check
offers `load_state_dict` a state that was saved for another window length.

```{.python .input #data-path-resume}
%%tab pytorch
T, G = 1024, 64  # the t1 window and global batch (sequences)
stream = PackedStream(train, T, G, seed=0)
stream.step = 37  # the run dies here; a fresh process resumes
resumed = PackedStream(train, T, G, seed=1)  # the state restores seed 0
resumed.load_state_dict(stream.state_dict())
identical = sum(torch.equal(stream.batch(37 + s)['input_ids'],
                            b['input_ids'])
                for s, b in zip(range(50), resumed))
print(f'resume at 37: {identical} of 50 batches identical')

def windows(world):  # the windows of steps 0-9 on all ranks, sorted
    ranks = [PackedStream(train, T, G, rank=r, world=world)
             for r in range(world)]
    return sorted(row.numpy().tobytes() for s in range(10) for rank in ranks
                  for row in rank.batch(s)['input_ids'])
one, two, four = windows(1), windows(2), windows(4)
print(f'world sizes 1, 2, 4: {"same" if one == two == four else "different"}'
      f' {len(one)} windows at 10 steps')
skipped = PackedStream(train, T, G, skip=(3,))
physical = next(p for p in range(10) if torch.equal(
    skipped.batch(3)['input_ids'], stream.batch(p)['input_ids']))
print(f'skip=(3,): logical step 3 = physical step {physical}')
try:
    stream.load_state_dict(PackedStream(train, 2 * T, G).state_dict())
except ValueError as e:
    print(f'layout check: ValueError: {e}')
assert identical == 50 and one == two == four and physical == 4
```

All of it holds, and holds as an equality. Fifty of fifty batches are
identical after the resume, where the saved state overrode the wrong seed.
With one, two and four ranks the run processes the same 640 windows in ten
steps. The cell compares the ten steps taken together; that every single step
agrees as well follows from the construction, since the ranks only divide the
slice of their step. Step 3 of the stream that skips is step 4 of the stream
that does not, and the wrong layout raises a `ValueError`. On no machine
should these four lines read otherwise.

### Data Parallelism

With several ranks the question of the loss returns. Under distributed data
parallelism (DDP, :numref:`sec_multi_gpu_concise`) every rank computes the
gradient of its own loss, and an allreduce, the operation that sums a tensor
over all ranks and hands every rank the result, averages the gradients. If
each rank divides its summed loss by its own count of valid targets, the
averaged gradient belongs to a mean of means over the ranks, and
:eqref:`eq_lm_pdp_cov` says by how much that is wrong.

The repair takes one more allreduce, of a single integer per rank. Before the
backward pass the ranks add up their counts to the global count $n$. Let
$s_r$ be the summed loss of rank $r$ and $R$ the number of ranks. Each rank
backpropagates $R s_r / n$, and the average that DDP takes over the ranks
gives

$$
\frac{1}{R} \sum_{r} \nabla \frac{R\, s_r}{n} = \nabla \frac{\sum_r s_r}{n}.
$$

The factor $R$ cancels against the average, and what remains is the gradient
of the token-weighted loss of the whole step.

The cell simulates two ranks with 1,000 and 300 valid targets inside one
process. The inputs of the second rank are shifted, so that the two ranks
differ systematically in their losses and gradients. Had they been drawn
alike, the two ways of dividing would differ by chance only, as the mean of
means did for the random logits above. The cell compares both ways with the
gradient of a single process that holds all the data.

```{.python .input #data-path-ddp}
%%tab pytorch
def ddp_loss(sum_loss, n_valid_global, world):
    """One rank's loss: DDP averages the ranks' gradients, so scaling by
    world over the global count of valid targets yields the gradient of
    the global token-weighted mean."""
    return sum_loss * world / n_valid_global

vocab = 128
torch.manual_seed(0)
W = torch.randn(vocab, 16, requires_grad=True)  # logits h W^T
ranks = [(torch.randn(n_r, 16) + r, torch.randint(0, vocab, (n_r,)))
         for r, n_r in enumerate((1000, 300))]  # unequal valid counts
N, world = sum(len(y) for _, y in ranks), len(ranks)

def ddp_grad(loss_of):  # DDP: the mean of the ranks' gradients
    return torch.stack([torch.autograd.grad(loss_of(
        *token_weighted_loss(h @ W.T, y)), W)[0]
        for h, y in ranks]).mean(0)
sum_all, n_all = token_weighted_loss(torch.cat([h for h, _ in ranks]) @ W.T,
                                     torch.cat([y for _, y in ranks]))
single = torch.autograd.grad(sum_all / n_all, W)[0]
glob = ddp_grad(lambda s, n: ddp_loss(s, N, world))
local = ddp_grad(lambda s, n: s / n)  # each rank divides by its own count
print(f'global count: max |Δ grad| = {(glob - single).abs().max():.1e}')
print(f'local count: max |Δ grad| = {(local - single).abs().max():.4f}')
assert (glob - single).abs().max() <= 1e-6
assert (local - single).abs().max() >= 1e-3
```

With the global count the averaged gradient equals the single-process
gradient to rounding. With local counts its largest error is about 0.07,
seven orders of magnitude above the rounding of the first line. No GPU
exchanged anything in this cell. The training loop of the next section
performs the same allreduce between real processes.

## Measurements

So far nearly every check was an equality or a count, and such checks read
the same on any machine. Three questions remain that need a stopwatch or a
training run: what packing gains over padding, what the mask and the stream
cost, and whether the mask changes the model.

### Throughput of Four Pipelines

We time training steps of one model under four ways of preparing its input.
The model is the small preset of :numref:`sec_lm_reference_model`, a decoder
of width 384 with 25 million parameters that the code calls `t1`, compiled
and run on one RTX 4090. Every step processes 65,536 positions, either as 64
windows of 1,024 tokens or as 16 windows of 4,096.

- `padded`: one document per row, cut after $T$ tokens, the rest of the row
  padded;
- `packed`: packed windows under plain causal attention, the leaking variant
  of the first cell;
- `sdpa-mask`: packed windows with the dense boolean mask;
- `flex-mask`: packed windows with the block mask of FlexAttention.

What we count is *useful* tokens per second, that is, valid targets only. A
padded position costs as much compute as any other and teaches nothing. The
table gives the median over 50 steps and the interquartile range (IQR), the
range that holds the middle half of the steps, together with the share of
padding and the peak memory. We call two pipelines different only if their
ranges do not overlap. The ranges describe the steps of one session and say
nothing about a second one, so a difference of a few percent is not a
finding.

```{.python .input #data-path-throughput}
%%tab pytorch
tp = d2l.packing_throughput(
    d2l.r2_config('t1'), pipelines=('padded', 'packed', 'sdpa-mask',
                                    'flex-mask'),
    seq_lens=(1024, 4096), steps=50)
d2l.plot_intervals(
    tp.pipeline.unique(),
    {f'T = {T}': (g.tok_s / 1e3, g.tok_s_q1 / 1e3, g.tok_s_q3 / 1e3)
     for T, g in tp.groupby('T')},
    'pipeline', 'useful tokens/s (thousands)')
print(f'{"pipeline":<10} {"T":>5} {"useful tok/s":>13} {"IQR":>10} '
      f'{"padding":>8} {"peak GiB":>9}')
for r in tp.itertuples():  # tokens/s in thousands: median, quartiles
    iqr = f'{r.tok_s_q1 / 1e3:.0f}-{r.tok_s_q3 / 1e3:.0f}k'
    row = (f'{r.tok_s / 1e3:>12.0f}k {iqr:>10} {r.padding:>8.0%} '
           f'{r.peak_gib:>9.1f}' if r.status == 'ok' else f'{r.status:>13}')
    print(f'{r.pipeline:<10} {r.T:>5} {row}')
```

Consider padding first. At a window of 1,024 tokens, 38% of the positions in
the padded pipeline are padding, and at 4,096 it is 78%, since a median
document of some 600 tokens fills little of such a row. Packing therefore
delivers about 1.6 times the useful tokens per second at the short window and
more than 4 times at the long one. Padding has a second cost, which the table
does not show: whatever a document holds beyond its first $T$ tokens is never
read.

Now the mask. The dense boolean mask costs a quarter of the throughput at
1,024 tokens and more than half at 4,096, and it raises the peak memory from
about 7 GiB to about 10 and 19 GiB. The memory tells us what kind of work was
added. For the same number of positions the extra memory is four times
larger at the long window, which is how a table over all $T^2$ pairs of a
window grows. The kernels of the `packed` and `flex-mask` pipelines never
hold such a table (:numref:`sec_attention-at-scale` showed how a fused
attention kernel avoids it). The block mask costs a few percent at most at
1,024 tokens, 2% in this run. At 4,096 its range overlaps that of the
pipeline without a mask, and at both lengths it needs no more memory than no
mask at all. The mask is nearly free with the right kernel and expensive
with the wrong one.

The advice is short: pack, mask with the block mask on a GPU, and keep the
dense mask for the CPU and for tests, where its simplicity is what we want.
Production code also takes a third route and passes the cumulative document
lengths to an attention kernel for sequences of variable length, such as
`flash_attn_varlen_func` of the FlashAttention package, which treats the
documents of a row as separate sequences.

### Data Wait

A GPU that waits for its input is idle at full cost. The time that a step
spends waiting for its batch is called *data wait*. The cell times the stream
for batches of 64 windows of 1,024 tokens and sets the result against the
duration of the `flex-mask` training step from the table above.

```{.python .input #data-path-data-wait}
%%tab pytorch
batches = iter(PackedStream(train, 1024, 64))  # the t1 window, batch
t_batch = d2l.Benchmark(lambda: next(batches), warmup=5, repeats=50).time
t_step = tp.set_index(['pipeline', 'T']).step_ms[('flex-mask', 1024)] / 1e3
print(f'stream: {1e3 * t_batch:.1f} ms per batch (64 × 1,024 tokens)')
print(f't1 training step ({tp.gpu.iloc[0]}): {1e3 * t_step:.0f} ms; '
      f'data wait {t_batch / t_step:.1%} of a step')
```

The stream needs well under 1% of a step. The digits of this line change from
run to run, because it is timed live, and the order of magnitude does not.
Reading integers through a memory map is cheap next to a training step, even
for a small model, and the stream does it inside the training process,
without workers. Had the share been large, the place to look would have been
the reading, since packing itself adds only a few comparisons and two
cumulative operations per batch.

### Training with and without the Mask

Does the mask change the model that training produces? We train the small
preset six times for 25 million tokens: with and without the mask, for seeds
0, 1 and 2. The two runs of a seed share their initial weights and, thanks to
the stream, their batches, so they differ only in what attention may see.
Both models are validated under the document mask, so that every document is
read on its own, as it would be at inference. For the three pairs the cell
reports the mean of the paired differences with a 95% $t$ interval. Its
multiplier for two degrees of freedom is 4.3, where a large sample would have
1.96.

```{.python .input #data-path-mask-runs}
%%tab pytorch
runs = d2l.packing_comparison(d2l.r2_config('t1'), tokens=25_000_000,
                              seeds=(0, 1, 2))
for r in runs.table.itertuples():
    print(f'seed {r.seed}: masked {r.masked:.3f}, unmasked {r.unmasked:.3f}')
diff = runs.table.unmasked - runs.table.masked
mean, half = d2l.t_interval(diff)
print(f'paired difference (unmasked − masked): {mean:.3f} ± {half:.3f} '
      f'(95% t, {len(diff) - 1} dof)')
print('no conclusion' if abs(mean) <= half else
      f'unmasked {"higher" if mean > 0 else "lower"}: the interval excludes 0')
```

All six losses lie near 5.2 nats after so short a run. The three differences
have both signs, and their interval runs from about $-0.09$ to $+0.12$ nats.
What the experiment supports is therefore a bound: at 25 million tokens the
mask changes the validation loss by about a tenth of a nat at most, if it
changes it at all. Anything smaller is beyond three seeds, and we cannot say
whether it is there. What the unmasked model does with the strangers in its
window can be measured more directly.

For a query of an unmasked model, call the attention weight that it places
on earlier tokens of *other* documents its *leak*. A softmax gives every
visible key some weight, so the leak is positive in any model whatsoever. The
useful comparison is with the share that uniform attention over all visible
keys would put there. The cell plots the leak of every block of the unmasked
model with seed 0 and draws the uniform share as a dashed line. Both are
averaged over the queries that can see at least one token of another
document, over the heads, and over those of 64 validation windows that hold
more than one document. The intervals are 95% intervals over the windows.

```{.python .input #data-path-leak}
%%tab pytorch
leak = runs.leak
axes = d2l.plot_intervals(leak.layer + 1,
                          {'unmasked, seed 0': (leak.leak, leak.lo, leak.hi)},
                          'block', 'attention mass on other documents',
                          reference=leak.uniform.iloc[0])  # uniform attention
axes.set_ylim(bottom=0)
uniform = leak.uniform.iloc[0]
below = (leak.layer[leak.hi < uniform] + 1).tolist()  # 95% interval below
run = len(below) > 1 and below == list(range(below[0], below[-1] + 1))
names = f'{below[0]}–{below[-1]}' if run else ', '.join(map(str, below))
print(f'uniform-attention share {uniform:.2f}; leak below it in '
      f'{len(below)} of {len(leak)} blocks' + (f' ({names})' if below else ''))
print('leak / uniform share, block 1 to {}: {}'.format(
    len(leak), ' '.join(f'{x:.2f}' for x in leak.leak / uniform)))
```

The uniform share is 0.67. This may look high for a corpus whose mean
document nearly fills a window. But the queries of the first document in a
window see no other document and are not counted, and for every later query
all the tokens before the start of its document belong to others. The first
block attends almost as blindly as uniform attention would and puts about
nine tenths of the uniform share on other documents. From the second block on
the leak lies clearly below the line. It falls to about a seventh of the
uniform share in block 7 and rises somewhat in the last block, which one seed
cannot explain.

It is tempting to conclude that the model, never told to keep to one
document, has learned to look away from its neighbors. The plot does not show
that. The keys of other documents are always the farther ones, and a trained
model tends to prefer near keys whatever document they belong to, so a leak
below the line may be nothing but a taste for recent text. What the plot does
show is that a softmax cannot close its eyes, and the first block hardly
tries. Even the block that leaks least gives other documents a seventh of the
uniform share, which is roughly a tenth of the attention of the queries
counted here. The mask removes all of it in one line. We have one model and
one seed, so the numbers give a direction and no more.

The data path now does what we asked of it, at under one percent of a step.
The other ninety-nine belong to the model and its optimizer, which so far we
have taken on trust.

## Summary

A pretraining run should be able to say which tokens it trained on at every
step, and we obtained this by making the batch at step $t$ a function of the
token files, the seed and $t$. Windows on a fixed grid, a seeded permutation
of their indices and a count of the batches consumed give a stream that
resumes after an interruption, does not depend on the number of GPUs, and
can skip a batch by its step. Documents that are packed into one window are
kept apart by a mask that allows attention within a document only, and with
it a document's logits equal its logits alone. Rotary positions need no
restart per document for this, and a learned table does. The loss of a step
is the sum over all valid targets divided by their global count, across
micro-batches and ranks, and the mean of means differs from it by a
covariance between size and loss. Packing delivered from 1.6 to more than 4
times the useful tokens per second of padding, the document mask was nearly
free as a block mask and expensive as a dense one, and the stream took under
1% of a step. Training without the mask changed the validation loss by about
a tenth of a nat at most, which is all that three seeds at 25 million tokens
can show, and the unmasked model still put between a seventh and nine tenths
of the uniform share of its attention on other documents.

## Exercises

1. **Token weights and sequence weights.**
    1. Show that the gradient of the token-weighted loss with respect to the
       logits of one valid target is
       $(\textrm{softmax}(\mathbf{z}) - \mathbf{e}_y)/n$, where
       $\mathbf{e}_y$ is the one-hot vector of the target and $n$ the number
       of valid targets of the step.
    1. A batch holds two rows, one with 1,000 valid targets and one with 10.
       A loss function averages within each row first and then over the two
       rows. By what factor does a token of the short row outweigh a token of
       the long row in the gradient? Which documents of a corpus does a model
       trained in this way fit at the expense of which others?
    1. Show that under DDP the average over the ranks of the gradients of
       `ddp_loss` is the gradient of the token-weighted loss of the step.
       Can the counts be allreduced after the backward pass instead? What
       must each rank backpropagate then, and what must happen to the
       gradient before clipping and the optimizer step?
   :exlabel:`ex_lm_data_path-weights`

1. **Position restarts.** The proposition of this section showed that RoPE
   needs no restart of the positions, and its proof that a learned table
   does.
    1. Where does the argument fail for the sinusoidal encoding of
       :numref:`subsec_pos-sinusoidal`, which is added to the embeddings but
       whose inner products depend on position differences?
    1. A model with a learned table is trained on packed windows of 1,024
       tokens without restarts and with the document mask. Which rows of the
       table has a document of 50 tokens at the end of a window used? What
       do you expect when this model is given a prompt of 50 tokens at
       inference?
   :exlabel:`ex_lm_data_path-restart`

1. **Cut documents.**
    1. Evaluate :eqref:`eq_lm_pdp_cut` at $T = 1{,}024$ for a corpus in which
       half of the documents have 100 tokens and half have 10,000. Why is the
       share of tokens in cut documents so much larger than the share of cut
       documents?
    1. Suppose that documents are fitted whole into windows and only
       documents longer than a window are cut. Derive the share of tokens in
       cut documents under this scheme.
    1. [code] Evaluate your formula on the document lengths of the training
       shard (the array `ell` of the cell that counts the cuts) for the six
       window lengths of the table and compare. Then implement first-fit
       decreasing on the lengths, with every document longer than $T$ divided
       into full windows and a remainder, and report the share of padding at
       $T = 1{,}024$ and $4{,}096$. Is a window still a function of its
       index?
   :exlabel:`ex_lm_data_path-cuts`

1. **The restart, counted.** A run over $M$ windows with batches of $G$
   crashes at step $c$ and restarts with a fresh permutation.
    1. Derive the expected number of windows among the next $u$ batches that
       the run has already seen, and its standard deviation under a binomial
       approximation. Is the 177 of the cell within two standard deviations
       of the expectation?
    1. A second restart script keeps the seed and starts again at step 0.
       For a run of 50 steps that crashed at step 40, which windows are
       repeated and which are never seen?
    1. A third script keeps the seed, draws 40 batches and discards them.
       Under which conditions does it reproduce the planned batches, and
       why is it still a fragile design once several ranks or a skipped
       batch are involved?
   :exlabel:`ex_lm_data_path-restart-count`

1. **The tiles of a block mask.** FlexAttention skips every
   $128 \times 128$ tile of the score matrix in which the mask allows no
   pair.
    1. For a window of $T$ tokens that holds documents of equal length $m$,
       with $128 \ll m \ll T$, estimate the share of the tiles of the causal
       triangle that contain an allowed pair.
    1. [code] Build the boolean document mask of the first 64 training
       windows at $T = 4{,}096$ with `doc_ids_from_eos`, cut it into tiles
       and measure this share. Compare it with your estimate for the mean
       document length.
    1. Does your count help to explain why the `flex-mask` pipeline was as
       fast as the `packed` pipeline at this window length? What would you
       measure to make sure?
   :exlabel:`ex_lm_data_path-tiles`

1. **The uniform share.** The leak was compared with the share of attention
   that uniform attention puts on other documents, averaged over the queries
   that have at least one such key in view.
    1. A window holds two documents of equal length. Show that the uniform
       share tends to $\ln 2 \approx 0.69$ as the documents grow.
    1. Show that for $D$ documents of equal length it tends to the average of
       $d \ln(1 + 1/d)$ over $d = 1, \ldots, D - 1$, and evaluate it for
       $D = 4$.
    1. The measured share was 0.67 for windows of 1,024 tokens of a corpus
       whose mean document has about a thousand tokens. Why do windows that
       hold a single document not lower this number, and what do the windows
       that hold many short documents do to it?
   :exlabel:`ex_lm_data_path-uniform`

1. [code] **A permutation without an array.** `PackedStream` stores a
   permutation of all window indices, 8 bytes per window. For a corpus of
   four trillion tokens at $T = 4{,}096$ this is about 8 GB in every
   process.
    1. Build a keyed bijection on $\{0, \ldots, M - 1\}$ from a Feistel
       network on the next power of four, with a keyed hash as its round
       function, and return to the domain by cycle walking: apply the network
       again until the result is below $M$. Check that it is a bijection for
       $M = 10{,}000$ and that two separate processes compute the same order.
       Why may the round function not be Python's built-in `hash`?
    1. Replace the permutation in a copy of `PackedStream` by your bijection
       and repeat the four checks of this section. What is the state of the
       stream now?
   :exlabel:`ex_lm_data_path-feistel`

1. **A mixture that stays exact.** A stream is to draw every window from one
   of five sources with fixed probabilities, and the batch at step $t$ is
   still to be a function of the files, the seed and $t$. Where do you keep
   the position within each source, and how do you find it at step $t$
   without replaying the steps before it? Which of the three properties
   (resume, elasticity, skip) is the hardest to keep?
   :numref:`sec_lm_continued_pretraining` builds such a stream.
   :exlabel:`ex_lm_data_path-mixture`

<!-- slides -->

::: {.slide}
::: {.cover}
[Dive into Deep Learning · §21.1]{.kicker}

Every batch a function of the files, the seed and the step<br>**packing · document masks · token-weighted loss · resumable streams · throughput**
:::
:::

::: {.slide title="From a One-File Run to a Pretraining Run"}
[The question]{.kicker}

A small GPT can cut random windows from one file and never record which. A
pretraining run cannot be so casual.

::: {.d2l-note .rule}
The batch at step $t$ is a function of the files, the seed and $t$, and of
nothing else.
:::

| | small run | pretraining run |
|---|---|---|
| corpus | one file, random offsets | 95,793 documents and 100M tokens; mean length 1,044 tokens, median 628 |
| interruption | start again | resume at the step where the run stopped |
| devices | one GPU | several processes divide each batch |
| failures | visible | silent: every broken variant trains and reports a loss |
:::

::: {.slide title="Failure 1: Packed Documents Read Each Other" layout="tall-output"}
[Silent failures]{.kicker}

::: {.cols}
::: {.col}
- **Packing** writes documents end to end, each closed by an EOS, and cuts
  windows of $T$ tokens, so no position is spent on padding.
- Causal attention then lets a token read every earlier document in its
  window.
- The **document mask** allows a pair only if the key is not later and lies
  in the same document: three triangles for documents of 5, 4 and 3 tokens.
- Second document of an untrained model: equal to its logits alone with the
  mask, changed by 0.3 without it.
:::

::: {.col .fig .big}
@!data-path-opening-leak
:::
:::
:::

::: {.slide title="Failure 2: A Restart That Re-Seeds Its Shuffle"}
[Silent failures]{.kicker}

A run over 10,000 windows in batches of 64 dies at step 40. The restart draws
a new permutation and continues at step 40 of it. By then 2,560 windows are
used, so about a quarter of the next 640 should be repeats.

@data-path-opening-restart

::: {.d2l-note .warn}
Neither failure raises an error. The remedy for this one is a stream that
computes each batch from the step number.
:::
:::

::: {.slide title="Three Levels of Exactness"}
[The requirement]{.kicker}

A reproducible dataset does not make a reproducible run: seeds fix which
numbers are drawn, not the order in which a GPU kernel adds them. A data path
can deliver the middle level.

| level | guarantee | provided by |
|---|---|---|
| same data | the same tokens in the same order on disk | token files with a hash per file |
| same batches | the batch at step $t$ after any restart and on any number of GPUs; a loss that does not depend on how the batch is packed or divided | the stream, the mask and the loss of this deck |
| same arithmetic | the same bits in every weight after every step | deterministic kernels, at a cost in speed |
:::

::: {.slide title="Token Shards: Integers on Disk, No Text in Training"}
[The corpus]{.kicker}

Every document was tokenized once (32,768 pieces) and stored as its ids plus
one EOS (id 0): a flat `uint16` array, an index of document offsets and a
manifest with a SHA-256 hash per file.

@data-path-shards

::: {.d2l-note}
A minority of long documents holds a large part of the tokens. A vocabulary
above 65,536 pieces would wrap around in `uint16`, so the format switches to
`uint32` there.
:::
:::

::: {.slide title="Document Ids and Positions from the EOS Tokens"}
[Packing]{.kicker}

::: {.cols .vc}
::: {.col}
- **An EOS belongs to the document it ends** and is a target: the model must
  learn where documents end.
- **Nothing is predicted from an EOS:** the next token begins an unrelated
  document, so that target is ignored ($-100$).
- **Positions restart** at every document start and at the start of a window,
  where a cut document continues as a fragment.
:::

::: {.col .fig}
The window `5 6 EOS 7 EOS EOS 8` (EOS has id 0) holds four documents, the
third of which is its EOS alone:

@!data-path-doc-ids-fixture

`doc_ids` counts the EOS tokens strictly before a token, and `pos_ids`
subtracts the index at which its document starts.
:::
:::
:::

::: {.slide title="Three Ways to Hand the Mask to the Kernel"}
[Packed attention]{.kicker}

The rule is one line. At $T = 4{,}096$ what matters is the form in which the
attention kernel receives it.

@-data-path-packed-attention[5-7]

| backend | what the kernel receives | use |
|---|---|---|
| `sdpa` | a dense boolean mask, $T \times T$ entries per window | any device; the reference in tests |
| `flex` | the rule, compiled into a block mask of $128 \times 128$ tiles; tiles without an allowed pair are skipped | training on a GPU |
| `math` | explicit scores | experiments that change the scores |
:::

::: {.slide title="Why Rotary Positions Need No Restart"}
[Packed equals alone]{.kicker}

**Claim.** With the document mask, every token has the same state at every
layer in the window as when its document is the only input.

- **Input:** the embedding depends on the token only; RoPE adds nothing to
  it.
- **One block up:** the mask allows the earlier keys of the token's own
  document, the same keys as alone. The scores depend on the two states,
  equal by induction, and on the position difference $p_i - p_j$.
- **A shift cancels:** the same offset on $p_i$ and $p_j$ leaves $p_i - p_j$
  unchanged. Normalization and the feed-forward layer act on each token
  separately.

::: {.d2l-note .rule}
A learned table adds a vector for the absolute position at the input, so the
first step fails unless positions restart.
:::
:::

::: {.slide title="Packed Equals Alone, in Five Settings"}
[Packed equals alone]{.kicker}

Documents of 5 and 9 tokens share a window. Each document's logits are
compared with its logits alone; the table gives the largest absolute
difference.

@!data-path-packed-equals-alone

::: {.d2l-note}
Equality to fp32 rounding wherever the induction predicts it, 0.3 without the
mask, and 0.5 for a learned table without the restart. The stream always
delivers per-document positions, so one batch is correct for both kinds of
model.
:::
:::

::: {.slide title="Documents Cut by a Window Boundary"}
[The cost of packing]{.kicker}

::: {.cols .vc}
::: {.col}
- The grid of windows ignores documents. After a boundary a document
  continues as a fragment whose first tokens have almost no context.
- A document of $m$ tokens has $m - 1$ gaps. With a uniformly distributed
  start, a boundary falls into one with probability $\min(1, (m-1)/T)$.
- Weighting documents by their tokens gives the share of tokens in cut
  documents:

$$f_{\textrm{cut}}(T) = \frac{\mathbb{E}[m \min(1, (m-1)/T)]}{\mathbb{E}[m]}$$
:::

::: {.col .fig}
@!data-path-window-cuts[out=2]
:::
:::
:::

::: {.slide title="Predicted and Counted Cut Shares"}
[The cost of packing]{.kicker}

::: {.cols .vc}
::: {.col}
- The prediction uses the lengths only; the count uses the true grid of the
  training shard. They agree to within 0.001.
- **86%** of all tokens lie in a cut document at $T = 1{,}024$, **half** at
  4,096 and **a third** at 8,192: the long tail of the histogram.
- A long document must be cut somewhere; a short one is cut only by the
  grid. Best-fit packing cuts only documents longer than a window, at the
  cost of some padding.
:::

::: {.col .fig}
@!data-path-window-cuts[out=1]
:::
:::
:::

::: {.slide title="Token-Weighted Loss and the Mean of Means"}
[The loss]{.kicker}

Micro-batch $k$ has $n_k$ valid targets with mean loss $\bar\ell_k$;
$\mathbb{E}_k$ is a plain average over the micro-batches of a step, and
$\bar n = \mathbb{E}_k[n_k]$.

$$\ell = \frac{\sum_k n_k \bar\ell_k}{\sum_k n_k} = \frac{\mathbb{E}_k[n_k \bar\ell_k]}{\bar n}, \qquad \tilde\ell = \mathbb{E}_k[\bar\ell_k], \qquad \tilde\ell - \ell = -\textrm{Cov}_k\Bigl(\frac{n_k}{\bar n}, \bar\ell_k\Bigr)$$

- $\ell$ gives every valid target of the step the same weight, however the
  step is divided; $\tilde\ell$ lets each micro-batch report its own mean.
- They differ by the covariance of size and loss: zero for equal sizes, and
  $\tilde\ell$ too high when the small micro-batches are the hard ones.
- 1,024 targets at 3.0 and 300 at 4.0: $\ell = 3.23$ and $\tilde\ell = 3.50$.
  Each of the 300 tokens received 3.4 times the weight.
:::

::: {.slide title="Accumulate Sums, Divide Once by the Global Count"}
[The loss]{.kicker}

Eight micro-batches of 300 to 1,024 targets with random logits in fp64:
accumulated sums against one pass over all tokens, and the mean of means
against the covariance.

@!data-path-token-weighting

::: {.d2l-note .warn}
Mask the loss as well as attention. The target after an EOS is the first
token of an unrelated document and is set to $-100$; otherwise the model must
guess the first word of one page from the last position of another.
:::
:::

::: {.slide title="Chunking Keeps the Logits out of Peak Memory"}
[The loss]{.kicker}

Logits for 8 windows of 1,024 tokens over 32,768 pieces take
$8 \cdot 1{,}024 \cdot 32{,}768 \cdot 4$ bytes, or 1 GiB in fp32: about 85
times the hidden states of a layer of width 384, and backpropagation holds
several copies.

@!data-path-chunked-memory

::: {.d2l-note}
`chunked_lm_loss` computes the logits of one chunk of positions at a time,
keeps two sums and recomputes each chunk in the backward pass. This is
activation checkpointing for the output layer alone, at the cost of one more
pass through it.
:::
:::

::: {.slide title="A Stream Whose State Is One Integer"}
[The resumable stream]{.kicker}

The batch is computed from the step number, and nothing is remembered between
steps.

@-data-path-packed-stream[17-23]

::: {.d2l-note .rule}
A permutation of the window indices is seeded by (seed, epoch). Step $t$
takes entries $tG$ to $(t+1)G - 1$, and rank $r$ every entry whose place in
that slice is $r$ modulo the number of ranks. The state is one count, saved
with the seed, the skipped steps and a hash of the file layout.
:::
:::

::: {.slide title="Resume, Elasticity, Skip and the Layout Check"}
[The resumable stream]{.kicker}

- **Resume:** a stream stopped at step 37 is restored into one that was
  created with the wrong seed, and the state overrides it.
- **Elasticity:** the global batch of a step does not depend on the number of
  ranks; only its division among them does.
- **Skip:** a harmful batch is removed by its step number, and later steps
  move up by one.
- **Layout:** a state saved for another window length is refused.

@!data-path-resume
:::

::: {.slide title="Several Ranks: Allreduce the Count before Backward"}
[Data parallelism]{.kicker}

DDP averages the gradients of the ranks. A rank that divides by its own count
of valid targets contributes to a mean of means. With $s_r$ the summed loss
of rank $r$, $R$ ranks and the global count $n = \sum_r n_r$, each rank
backpropagates $R s_r / n$:

$$\frac{1}{R} \sum_r \nabla \frac{R\, s_r}{n} = \nabla \frac{\sum_r s_r}{n}.$$

The factor $R$ cancels the averaging of DDP; the cost is one allreduce of an
integer per rank. Two simulated ranks with 1,000 and 300 targets:

@!data-path-ddp
:::

::: {.slide title="Useful Tokens per Second under Four Pipelines"}
[Measurements]{.kicker}

::: {.cols .vc}
::: {.col}
- A decoder of 25M parameters on one RTX 4090, 65,536 positions per step;
  medians and quartiles over 50 steps.
- **Padding** wastes 38% of the positions at $T = 1{,}024$ and 78% at 4,096,
  so packing gives 1.6 and more than 4 times the useful tokens per second.
- **Dense mask:** a quarter slower at 1,024 and more than half at 4,096.
- **Block mask:** 2% slower at 1,024 in this run, no measurable cost at
  4,096.
:::

::: {.col .fig}
@!data-path-throughput[out=2]
:::
:::
:::

::: {.slide title="The Mask Is Nearly Free with the Right Kernel"}
[Measurements]{.kicker}

@!data-path-throughput[out=1]

::: {.d2l-note}
The dense mask raises the peak memory from about 7 GiB to 10 and 19 GiB, as a
table over all $T^2$ pairs of a window would. Pack, use the block mask on a
GPU, and keep the dense mask for tests. The stream itself takes under 1% of a
step.
:::
:::

::: {.slide title="An Unmasked Model Still Reads Its Neighbors"}
[Training with and without the mask]{.kicker}

::: {.cols .vc}
::: {.col}
- Three paired seeds at 25M tokens: loss differences of both signs. **No
  effect above about 0.1 nats**; a smaller one is not resolved.
- **Leak:** the attention weight on earlier tokens of other documents, for
  queries that can see one. Uniform attention would put 0.67 there (dashed).
- Block 1 leaks about nine tenths of the uniform share, block 7 about a
  seventh. Other documents are the farther keys, so a taste for recent text
  may explain the drop.
- A softmax cannot give zero weight; the mask removes the leak in one line.
:::

::: {.col .fig}
@!data-path-leak[out=2]
:::
:::
:::

::: {.slide title="Check: Three Quick Calculations"}
[Check]{.kicker}

1. A document of 513 tokens is packed into windows of 1,024. How likely is it
   to be cut? And a document of 3,000 tokens?
2. Two ranks hold 1,000 and 300 valid targets with summed losses $s_0$ and
   $s_1$. Which loss does each rank backpropagate?
3. A run on two GPUs dies at step 100 and resumes on four. Which windows does
   step 100 train on?

::: {.d2l-note .fragment .fade-up}
**Answers.** (1) $512/1{,}024 = 1/2$; with certainty, since $m - 1 \ge T$.
(2) $2 s_r / 1{,}300$: the summed loss times the number of ranks, over the
global count. (3) The same $G$ windows as planned; only their division among
the ranks changes.
:::
:::

::: {.slide title="Summary: Each Part of the Path and Its Test"}
[Takeaways]{.kicker}

| part | rule | check | measured |
|---|---|---|---|
| document mask | same document and not later | packed logits equal alone logits | a few percent at most as a block mask, a quarter to more than half of the throughput as a dense mask |
| positions | restart at every document | required by a learned table, not by RoPE | 0.5 logit change without it for a learned table |
| loss | sum over valid targets, divided by the global count | accumulated equals single pass; mean of means is off by $-\textrm{Cov}$ | 3.23 against 3.50 in the two-batch case |
| chunked loss | logits of one chunk at a time | same loss and gradient | 0.7 GiB in place of 3 GiB |
| stream | batch computed from files, seed and step | resume, any number of ranks, skip | under 1% of a step |
| packing | windows on a fixed grid | cut share predicted from the lengths | 1.6 to over 4 times the useful tokens of padding |
:::
