# Pretraining
:label:`chap_lm_pretraining`

The last language model that we trained from nothing was the small GPT of
:numref:`sec_gpt`. It read a single text file on one GPU, and its training
was over before anything had the time to go wrong. Since then we have
measured models that others trained (:numref:`chap_lm_pretrained`) and
prepared the text that such models learn from, down to the token files on
disk (:numref:`chap_lm_data`). The step from those files to a checkpoint we
have not yet taken. What is there in a pretraining run that so short a run
never shows, and how would we know that each part of it works?

The architecture will not tell us, for it is the transformer that we know.
What is new is the run. It lasts hours or days, so it is interrupted and
must go on with the batch at which it stopped. Nobody watches it, and
whether it went well is decided afterwards, from a log. It may compute in
eight bits where we used sixteen, and long after it has ended it may be
continued on new text or on longer inputs. For years this craft stayed
inside the few laboratories that could afford such runs. Several have since
published theirs whole, with configurations, logs and intermediate
checkpoints, so that it can now be taught from evidence.

We teach it on one run that a single machine can hold. The *reference
model* of this chapter is a decoder with 138 million parameters that reads
three billion tokens of the corpus of :numref:`chap_lm_data`. We build this
run and then change one thing at a time. Every section meets the same
difficulty: almost nothing that goes wrong in such a run raises an error. A
faulty run still trains, and it still reports a loss. So we work out what a
quantity should read before we measure it, and we set every difference
between two runs against the difference between two runs that share
everything but their random seed. More than once an expected effect turns
out smaller than this yardstick, and then we say so.

The chapter has three movements. The first is the run itself.
:numref:`sec_lm_data_path` makes its input exact, so that the batch of any
step can be produced again after a restart.
:numref:`sec_lm_reference_model` then trains the reference model, reads its
log column by column, and raises the learning rate until training fails,
since a well-tuned run offers no failure to study. The second movement
changes the run. Can its arithmetic drop to eight or four bits
(:numref:`sec_lm_low_precision`)? What does a finished model lose of what
it knew when it is continued on a new kind of text, and what can be done
about it (:numref:`sec_lm_continued_pretraining`)? Does a model that was
made to accept a window four times as long also use it
(:numref:`sec_lm_long_context`)? The third steps back to the two numbers
that all of this took for granted, the size of the model and the number of
its training tokens. How should they be chosen once the tokens that the
model will generate are counted as well (:numref:`sec_lm_budgets`)?

The ingredients of the recipe are not taught again. We assume AdamW and the
schedule of its learning rate (:numref:`sec_adamw`,
:numref:`sec_scheduler`), mixed precision
(:numref:`sec_memory_precision`) and rotary positions
(:numref:`subsec_pos-rope`). We also assume the rule for dividing a
training budget between parameters and tokens (:numref:`sec_scaling-laws`)
and paired error bars (:numref:`sec_lm_eval_suites`). Each is restated in a
clause where it is used. Everything here happens on one machine:
:numref:`chap_lm_hardware` looks at what the machine contributes to the
cost of a token, and :numref:`chap_lm_parallelism` at runs that span many.
Fine-tuning waits for :numref:`chap_lm_finetuning`, and rounding a finished
model for inference for :numref:`chap_lm_compression`.

The machine has four GPUs of 24 GB. The longest job, the reference run,
held all four for an evening, and most of the others took minutes to hours
on one. Each was run once, and its logs, checkpoints and evaluations are
published with the book: nobody should need four GPUs to read a chapter,
timings must come from a GPU that does nothing else, and later sections
must start from the same weights. A notebook downloads the results,
refuses them if their configuration differs from the call on its page, and
repeats what is cheap.
Many of its checks are equalities that run on a CPU in seconds, and the
rest fits on one GPU with 24 GB.

```toc
:maxdepth: 2

data-path
reference-model
low-precision
continued-pretraining
long-context
budgets
```

## Resources and Further Reading {.unnumbered}

The resources below accompany the sections of this chapter, and each names
the section it goes with. All are freely accessible online. If you read only
three, take build-nanogpt for a run that grows from an empty file, the Smol
Training Playbook for a run of real size as its authors ran it, and How
to Scale Your Model for the arithmetic. The chapter has no notebook of
further reading.

**Courses**

- [Stanford CS336: Language Modeling from Scratch](https://cs336.stanford.edu/) builds a language model piece by piece and tests every piece. Its [first assignment](https://github.com/stanford-cs336/assignment1-basics) ends in a training loop with checkpoints, the ground that :numref:`sec_lm_data_path` and :numref:`sec_lm_reference_model` cover, and its [assignment on scaling](https://github.com/stanford-cs336/assignment3-scaling) has students request small runs from a training service and fit a scaling law to them, the exercise that :numref:`sec_lm_budgets` carries out on twelve runs of our own.
- [CMU 11-711: Advanced Natural Language Processing](https://cmu-l3.github.io/anlp-spring2026) gives a lecture to pretraining and one to scaling laws, a shorter route through the questions of :numref:`sec_lm_reference_model` and :numref:`sec_lm_budgets`.

**Training runs in the open**

- Andrej Karpathy's [build-nanogpt](https://github.com/karpathy/build-nanogpt) starts from an empty file and arrives, one commit and one stretch of video at a time, at a reproduction of the 124M-parameter GPT-2, with gradient accumulation, several GPUs and evaluation during training. Watch it beside :numref:`sec_lm_reference_model`. His [nanochat](https://github.com/karpathy/nanochat) carries the same style through a whole small pipeline, from the tokenizer to a model that one can talk to.
- [modded-nanogpt](https://github.com/KellerJordan/modded-nanogpt) keeps the record of a public contest: who trains a small language model to a fixed validation loss in the shortest time. Its history shows which changes to a recipe shorten a run, the Muon optimizer of :numref:`sec_muon` among them, and it is the place to look before the last exercise of :numref:`sec_lm_reference_model`.
- The [Smol Training Playbook](https://huggingface.co/spaces/HuggingFaceTB/smol-training-playbook) tells how the 3B-parameter SmolLM3 was trained, by the people who trained it, including the checks that they made before and during the run. It is a longer companion to :numref:`sec_lm_reference_model`.
- The [SmolLM3 blog post](https://huggingface.co/blog/smollm3) gives the same recipe in short: three stages of pretraining, then two stages that lengthen the window and a stage of training on reasoning traces. The [intermediate checkpoints](https://huggingface.co/HuggingFaceTB/SmolLM3-3B-checkpoints) of these stages are public. :numref:`sec_lm_continued_pretraining` reads six of them, one per stage, for what each stage gained and what it cost on general text. The two long-context stages are the full-scale counterpart of :numref:`sec_lm_long_context`.
- [OLMo-core](https://github.com/allenai/OLMo-core) is the training code behind the OLMo models, whose reports are the source of the setting of Adam's epsilon and of the repeated n-gram filter in :numref:`sec_lm_reference_model`. Read its data loading and its checkpointing next to the stream of :numref:`sec_lm_data_path`.

**Systems and arithmetic**

- [TorchTitan](https://github.com/pytorch/torchtitan) is PyTorch's platform for pretraining at scale. Its data pipeline, with packing and a state that can be checkpointed, and its training loop are the production counterparts of :numref:`sec_lm_data_path` and :numref:`sec_lm_reference_model`.
- The [FlexAttention post](https://pytorch.org/blog/flexattention/) introduces the interface through which :numref:`sec_lm_data_path` hands its document mask to the attention kernel. Document masks are among its examples, and so is the soft cap on attention scores that :numref:`sec_lm_reference_model` tries as a remedy.
- [Supercharging Training using float8 and FSDP2](https://pytorch.org/blog/training-using-float8-fsdp2/) measures fp8 training with [`torchao`](https://github.com/pytorch/ao), the library that :numref:`sec_lm_low_precision` uses for two of its runs, on models of 1.8 to 405 billion parameters, and reports a higher throughput at an unchanged loss. Our small model shows the opposite in speed. Read the post after the section and work out what differs, the baseline included.
- [How to Scale Your Model](https://jax-ml.github.io/scaling-book/) counts the operations and the bytes of a transformer in training and in inference and sets them against what an accelerator offers. Its chapters on transformers and on inference go with the FLOP count of :numref:`sec_lm_reference_model` and the decode roofline of :numref:`sec_lm_budgets`.
- The slides of the tutorial [Efficiency in LLMs](https://alex.smola.org/posts/45-mlss-efficiency/) treat prefill and decode, rooflines and the eight-bit and four-bit number formats from the side of inference, the second of the two costs that :numref:`sec_lm_budgets` adds up.

<!-- slides -->

::: {.slide}
::: {.cover}
[Dive into Deep Learning · §21]{.kicker}

One pretraining run, built and then varied<br>
**data path · reference run · low precision · continued pretraining · long context · budgets**
:::
:::

::: {.slide title="A Short Run Shows Almost Nothing of a Pretraining Run"}
[The problem]{.kicker}

Our last GPT trained on one text file in under a minute. A pretraining run
has the same architecture and a different life.

::: {.d2l-note .warn}
Little that goes wrong in such a run raises an error. A faulty run still
trains, and it still reports a loss.
:::

| a pretraining run | what has to be right |
|---|---|
| lasts hours or days and is restarted | the batch of every step, the same before and after a restart |
| is watched by nobody | a log whose columns have values predicted in advance |
| may compute in eight or four bits | which tensors tolerate it, and what a step gains |
| is continued on new text or on longer inputs | what the model keeps, and whether it uses the length |
| has a budget | how large a model, and how many tokens |
:::

::: {.slide title="One Reference Run, and a Small Preset for the Rest"}
[Running example]{.kicker}

Every section works on the same two models, trained on the token files of
the data chapter with one recipe.

::: {.d2l-note}
The yardstick of the chapter: three seeds of the small preset end within
about 0.01 nats of each other. A difference between two runs counts only
when it is several times this spread, or has an interval that excludes zero.
:::

| | reference model | small preset |
|---|---|---|
| parameters | 138M | 25M |
| training tokens | 3.15B | 100M |
| window | 4,096 tokens | 1,024 tokens |
| one run | four 24 GB GPUs, about four hours | one GPU, minutes |
| used for | the run that is read, varied and reused | seeds, grids, runs made to fail |
:::

::: {.slide title="By the End of This Chapter You Can"}
[Goals]{.kicker}

- write a data stream whose batch at step $t$ depends on the files, the
  seed and $t$ only, and test it with equalities;
- predict the columns of a training log before the run, and tell collapsed
  attention from slow learning;
- say which tensors of a step can be cast to eight or four bits, and bound
  the speedup from a profile;
- continue a finished model on new text, read gain against forgetting, and
  use replay to forget less;
- extend a context window and measure whether the model uses it;
- find the model size that is cheapest over training and use, and say what
  a dozen runs can decide about a scaling law.

**Idea:** compute what a quantity should read before measuring it, and read
every difference between two runs against the spread between seeds.

**Uses:** AdamW and warmup-stable-decay; mixed precision; rotary positions;
the compute-optimal rule; paired error bars.
:::

::: {.slide title="Three Movements: the Run, Changes to It, Its Budget"}
[Chapter map]{.kicker}

Six sections in three movements. The next chapter turns to the hardware
that sets the rates measured here.

| movement | section | question |
|---|---|---|
| the run | The Pretraining Data Path | which batch does step $t$ see, after any restart and on any number of GPUs? |
| | The Reference Pretraining Run | what should each column of the log read, and what does a failure look like? |
| changes to it | Low-Precision Training | can the matrix products run in eight or four bits, and what does a step gain? |
| | Continued Pretraining and Mid-Training | what does a new domain cost in what the model knew, and what does replay save? |
| | Long-Context Training | does a model that accepts a longer window use it? |
| its budget | Training Budgets beyond the Compute Optimum | how large a model, once the tokens it will generate are counted? |
:::
