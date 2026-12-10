# Energy, Power and Cost
:label:`sec_lm_energy_cost`

Every section of this chapter has ended in a time: the milliseconds of a
decode step, the microseconds of a message, the seconds of an all-reduce.
Nobody is billed in milliseconds. A training run ends with an invoice or
with an electricity meter that has turned, and whoever serves a model has to
know what a million tokens cost before deciding what to charge for them. So
what does a token cost, in joules and in dollars, and what on a chip decides
either number?

The conversion is a division, and it is the same division twice. A chip
draws a certain number of joules per second and costs a certain number of
dollars per hour, and it does both whether or not it has anything useful to
do. In the same second or hour it produces some number of tokens. The energy
of a token is therefore the power of the chip divided by its token rate, and
the price of a token is the price of a chip-hour divided by the tokens of
that hour. A chip is paid for by the hour and used by the token.

Consider a card that answers a single user. In
:numref:`sec_lm_workload_hardware` such a card read all of its weights for
every token and left its arithmetic units nearly idle. Sixteen users could
have shared each of those reads. Nothing about the chip would have changed,
and every token would have cost a fraction of what it did. How busy a chip
is therefore decides the cost of a token before the choice of chip, its
clock or its price does.

The two numerators need study as well. :numref:`subsec_hw-energy` counted
picojoules per operation and per byte. Here we measure the watts of a whole
card, find that they depend on its clock, and ask what a power cap and a
lower clock do to training and to decode. We then measure the joules of a
token, and at the end we compute its price and the utilization above which
owning a chip is cheaper than renting one.

```{.python .input #energy-cost-imports}
%%tab pytorch
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

```{.python .input #energy-cost-extras}
%%tab pytorch
import collections
import pandas as pd
```

## The Power of a Chip
:label:`subsec_lm_hw_power`

What does a chip spend its watts on? One part is drawn whether or not
anything is computed: transistors leak, memory holds its contents, fans
turn, and the voltage regulators lose a share of whatever passes through
them. This is the *static* power $P_s$. The other part is *dynamic*. Every
time a gate switches, a charge proportional to the supply voltage $V$ moves
through that voltage, which takes an energy proportional to $V^2$, and gates
switch at the rate of the clock $f$. Dynamic power is therefore proportional
to $V^2 f$.

Voltage and clock are not independent. A circuit switches faster at a higher
voltage, and to a first approximation the highest clock that it sustains is
proportional to its voltage. A chip that lowers its clock may thus lower its
voltage too, which is called *dynamic voltage and frequency scaling*. If the
voltage follows the clock, the dynamic power grows as the cube of the clock,
and the power of the chip is

$$
P(f) \;=\; P_s + k f^3
$$
:eqlabel:`eq_lm_hw_power_model`

with a constant $k$ in watts per GHz cubed. (In this section $P$ is a power
in watts, as the outputs print it. The peak FLOP rate, which the rest of the
chapter calls $P$, is written $P_\textrm{peak}$ here.) The cube is the
reason why the last few hundred megahertz of a chip cost so many watts.
<!-- Figure slot: fig_lm_hw_power_model: static plus cubic dynamic power against the clock, the power limit as a horizontal line, and the work per joule with its maximum at f* -->

A datasheet does not state what a chip draws. It states a *thermal design
power* (TDP), the heat that the cooling must be able to carry away, and the
board enforces a limit with a power limiter that lowers clock and voltage
when a load would exceed it. On the cards of the box, as this chapter calls
the four RTX 4090 cards in one PCIe server on which this book is built
(:numref:`fig_pcie_topology`), the limit is a setting: 450 W by default,
movable between 150 and 510 W (:numref:`subsec_lm_hw_measure`). What a card
draws under a given load is a question for a measurement.

The card reports its own power through NVML, the library behind
`nvidia-smi`. On this generation of cards the reading `power.draw` is an
average over the last second, so we let each workload run for two seconds
before a window starts, and then sample ten times per second for ten
seconds. With the power we record the clock of the streaming multiprocessors
(SMs), the units that execute a kernel (:numref:`subsec_hw-gpu`), and the
reason, if any, for which the card reduced it. As in the earlier sections,
the table shows a recorded run on the box, and the last line of the output
is a live check on your GPU, from which we conclude nothing.

We look at three loads. In the first, a process has opened a CUDA context
and computes nothing. In the second, Qwen3-0.6B decodes for one user over a
cache of 512 tokens. The third is the product of two bf16 matrices with
8,192 rows and columns, the one large operation that reached 97% of the
datasheet peak in :numref:`sec_lm_accelerator_design`. Before you read the
output, make a guess: how far below its limit does a card sit while it
serves one user?

```{.python .input #energy-cost-idle-and-peak}
%%tab pytorch
prof = d2l.power_profile(workloads=('idle', 'decode-b1', 'matmul-8192'),
                         seconds=10)
w = prof.set_index('workload')  # mean board power (W), median SM clock
peak, light = w.loc['matmul-8192'], w.loc['decode-b1']
assert peak.power_w > 0.9 * prof.attrs['power_limit_w']  # E1: at the limit
assert peak.thr_SW_power_cap >= 0.5  # E1: the power limiter acted
assert peak.sm_mhz < light.sm_mhz  # E1: clocked below the light load
assert light.power_w < 0.6 * peak.power_w  # E1: decode draws far less
```

With a context open and nothing to do, the card draws 64 W. Decoding for one
user it draws 193 W, less than half of its limit. Only the matrix product
reaches the limit, at 448 W of 450, seven times the idle draw. A TDP is a
limit and says little about the draw, and an energy bill computed from it is
too high for every load but the heaviest.

The last two columns show the limiter at work. During the product the card
reports "SW power cap", the driver's name for the reason its clock was
reduced, and it runs at 2,505 MHz. Under the light decode load it held 2,760
MHz. The limiter thus took 255 MHz from the one load that could have used
them. :numref:`sec_lm_accelerator_design` warned that a rate without its
clock and its power is half a measurement. The reason is that under a heavy
load the power limit chooses the clock.

### The Energy-Optimal Clock
:label:`subsec_lm_hw_dvfs`

The limiter lowers the clock to keep the card within a limit. We may ask a
question that it does not ask: at which clock does a chip do the most work
per joule?

Let us start with the simplest case, a kernel that is compute-bound, so that
its rate is proportional to the clock. The energy that it spends per unit of
work is then proportional to

$$
\frac{P(f)}{f} \;=\; \frac{P_s}{f} + k f^2 .
$$

The two terms pull in opposite directions. Static power is drawn for as long
as the work takes, so its share of each operation shrinks as the clock
rises, which is an argument for hurrying. The dynamic energy of each
operation grows as the square of the clock, which is an argument for
patience. Setting the derivative $-P_s / f^2 + 2 k f$ to zero gives the
clock of least energy,

$$
f^* \;=\; \left(\frac{P_s}{2k}\right)^{1/3},
\qquad P(f^*) \;=\; \tfrac{3}{2}\, P_s .
$$
:eqlabel:`eq_lm_hw_f_star`

At the energy-optimal clock the dynamic power is half of the static power. A
chip with a large static draw should run fast, and a chip that leaked
nothing should crawl.

A numerical case shows the sizes involved. Its numbers are invented for the
purpose and are those of no card. Suppose that a chip draws 80 W of static
power and 300 W in total at its top clock of 1.4 GHz. Then
$k = 220 / 1.4^3 = 80$ W/GHz$^3$ and $f^* = (80 / 160)^{1/3} = 0.79$ GHz,
where the chip draws 120 W. It works at 57% of its top rate on 40% of the
power, which is 1.4 times the work per joule. A job that can wait saves
almost 30% of its energy.

A step that is not compute-bound changes the argument. If memory bandwidth
alone bounded a step, its duration would not depend on the clock of the SMs
at all, and every reduction of that clock would save energy at no cost in
time, until the clock itself became the bottleneck. Real steps lie between
the two extremes, and below we shall see where two of ours lie.

To test :eqref:`eq_lm_hw_power_model` we need the power of one kernel at
several clocks. `dvfs_fit` takes such a sweep. The model is linear in its
two unknowns $P_s$ and $k$, with regressors 1 and $f^3$, so the fit is
ordinary least squares. The function also returns what the fit will be
judged against: the clock with the least measured energy per FLOP and the
clock, if any, at which the measured power curve steepens. Two of its
precautions concern the instrument, and we come to them with the data.

```{.python .input #energy-cost-dvfs-fit-def}
%%tab pytorch
#@save
DVFSFit = collections.namedtuple('DVFSFit', [
    'P_s', 'k', 'f_star', 'f_min', 'f_knee', 'knee_x', 'step', 'edge',
    'locks', 'clocks', 'power', 'rate', 'left_out', 'spread', 'source',
    'a100'])

def dvfs_fit(log):  #@save
    """Fit P(f) = P_s + k f^3 (f in GHz: the clock each window ran at, one
    point per clock) by least squares to the locked-clock windows of the
    compute-bound workload; f* = (P_s / (2k))^(1/3) maximizes the work
    per joule. Locks whose rate says they ran at another clock than the
    one reported are left out (left_out: lock -> clock as run). f_min is
    the lock of least energy per unit of work, f_knee where the power
    curve steepens (knee_x: by how much), step the sweep's largest step,
    edge whether f_min is the lowest lock, spread the largest relative
    spread of a window's power across processes (NaN: one run)."""
    s = log[(log.kind == 'clock') & log.workload.str.startswith('matmul')]
    s = s.sort_values('setting')
    lock = s.setting.to_numpy() / 1e3
    i = int(np.argmin(s.power_w.to_numpy() / s.rate.to_numpy()))  # J/FLOP
    left_out = d2l._misreported_locks(s)  # {lock: clock its rate implies}
    s = s[~np.isin(s.setting.to_numpy() / 1e3, list(left_out))]
    f, P = d2l._clock_points(s)  # one point per clock as run: GHz, W
    A = np.stack([np.ones_like(f), f**3], axis=1)  # P is linear in 1, f^3
    (P_s, k), *_ = np.linalg.lstsq(A, P, rcond=None)
    spread = (log.attrs.get('spread') or {}).get('power_w')
    spread = (np.nanmax(np.asarray(spread, float)[s.index]) if spread
              else 0.0 if log.attrs.get('n_proc', 1) > 1 else math.nan)
    return DVFSFit(P_s, k, (P_s / (2 * k)) ** (1 / 3), lock[i],
                   *d2l._power_knee(f, P),
                   np.diff(lock).max() if len(lock) > 1 else math.nan,
                   i == 0, s.setting.to_numpy() / 1e3,
                   s.sm_mhz.to_numpy() / 1e3, s.power_w.to_numpy(),
                   s.rate.to_numpy(), left_out, spread,
                   log.attrs.get('source', ''), log.attrs.get('a100'))
```

Holding a clock fixed means locking it: `nvidia-smi -lgc f,f` sets the
lowest and the highest clock that the card may choose to the same value. The
command needs administrator rights, and a locked clock stays locked until
somebody resets it, so no cell of this book locks one. The cell below reads
a recorded sweep of one card of the box: nine locks from 600 to 3,000 MHz in
steps of 300 MHz, each with a 10-second window of the matrix product and of
two workloads that we meet in a moment, repeated in three processes. Expect
a single minimum of the energy per FLOP, as derived, and look for how far
below the card's usual clock it lies.

```{.python .input #energy-cost-dvfs}
%%tab pytorch
sweep = d2l.hw_clock_sweep_log()  # committed: a notebook never locks clocks
fit = d2l.dvfs_fit(sweep)
d2l.plot_dvfs(fit)
near = abs(fit.f_star - fit.f_min) <= fit.step  # within one sweep step
knee = abs(fit.f_knee - fit.f_min) < fit.step / 2  # least energy at the knee
assert near or knee or (fit.edge and fit.f_star <= fit.f_min + fit.step)  # E4
```

The fit returns a static power of 168 W and $k = 16.2$ W/GHz$^3$, hence
$f^* = 1.73$ GHz, where the model draws 252 W. The measurement disagrees.
The least energy per FLOP is at the 2.10 GHz lock, more than one step of the
sweep above $f^*$. The model misses, and the plot shows how. Up to 2.1 GHz
the measured power (circles) rises along a straight line. Above that clock
it rises 1.8 times as steeply. The cubic, which has to pass through both
parts, lies above the lowest point and below those in the middle, and it
puts its optimum (the dotted line) where the data are still straight.

The cubic law rests on a bold assumption: that the voltage follows the clock
all the way down. No circuit permits that. Below some voltage a circuit
stops working, and a chip whose voltage has reached this floor can lower
only its clock. Its dynamic power is then proportional to $f$, its total
power is $P_0 + a f$ with two constants $P_0$ and $a$, and its energy per
unit of work, proportional to $P_0 / f + a$, falls with every increase of
the clock. On a voltage floor, faster is more efficient. This holds up to
the clock at which the voltage has to rise, where the cube sets in and the
energy per unit of work turns upward. The minimum sits at the knee between
the two regimes. Our power curve has this shape, and its least energy is at
its knee, as the third line of the output says. We did not measure the
voltage, however. The voltage floor is a reading that is consistent with the
power curve, and no more than that.

Two lines of the output concern the instrument. The locks at 2.70 and 3.00
GHz both ran at 2.56 GHz, because the product reaches the power limit before
it reaches either clock. A lock is an upper bound, and a power limit can
undercut it. And at the lowest lock the card reported 600 MHz while the rate
of the product was that of about 0.74 GHz, so the fit leaves this lock out.
A reported clock is a measurement as well, and where it disagreed with the
arithmetic we believed the arithmetic.

How much is at stake? The squares in the plot give the measured work per
joule. At the 2.10 GHz lock the card does nearly a fifth more work per joule
than at the top of the sweep, at about four fifths of the rate, and from 1.5
to 2.4 GHz the curve is almost flat. The invented chip above gained 40%.
This card is run much closer to its optimum, and its optimum is broad. The
exact clock matters little. What matters is to know on which side of the
knee a load runs.

The last line of the output says that this sweep has not been run on a
data-center card ("C-T2" is our name for the planned measurements on one
A100 PCIe card with 40 GB). We can state what we expect of it. If the
reading above is right, the least energy per FLOP of the A100 will again lie
where its power curve bends, wherever a cubic fit puts $f^*$. If its power
curve shows no knee within the sweep, the cubic should find the minimum to
within one step of 300 MHz. One sweep on that card decides between the two.
Until it has been run, nothing in this section is a statement about an A100.
<!-- campaign: lm-hw-a100-clocksweep-v1 -->

The sweep itself is a short function, and we show it because the order of
its steps is the method: lock, measure, and restore the default clocks in a
`finally` clause, whatever happened in between. A clock left locked by a
script that crashed is a poor present for the next user of the machine. The
helper `hw_smi_card` wraps `nvidia-smi` for one card and adds a second
guard: if another user's process appears on the card while its clock is
locked, the clock is reset at once and the window is measured again later.
Where the driver refuses the lock, the function raises a `PermissionError`
and changes nothing.

```{.python .input #energy-cost-clock-sweep-def}
%%tab pytorch
def hw_clock_sweep(clocks, workloads, device=0):  #@save
    """Board power, clocks and work rate of each named workload with the SM
    clock locked at each of clocks (MHz) on visible GPU `device`; needs
    permission to lock clocks (sudo -n inside the regeneration)."""
    smi = d2l.hw_smi_card(device)  # nvidia-smi on that card, guarded
    if smi('-lgc', f'{clocks[0]},{clocks[0]}').refused:
        raise PermissionError('the driver refused to lock the SM clock')
    rows = []
    try:
        for f in clocks:
            smi('-lgc', f'{f},{f}')  # minimum = maximum: the clock is pinned
            rows += d2l._sweep_rows('clock', f, workloads, smi)
    finally:
        smi.restore('-rgc')  # back to the default clocks, or say it failed
    return pd.DataFrame(rows)
```

### Clock Locks and Power Caps
:label:`subsec_lm_hw_caps`

There are two ways to make a card draw less. A *clock lock* fixes the clock,
as in the sweep. A *power cap* lowers the power limit, with
`nvidia-smi -pl`, and leaves the choice of clock to the limiter. Do the two
cost the same? The sweep ran two more workloads to find out: a training step
of 8,192 tokens on the reference model of :numref:`sec_lm_reference_model`,
of which more below, and a decode step of Qwen3-0.6B for a single user. The
first table lists the locks from the top down. For each workload it gives
the time of a step and its ratio "x" to the time at the default clocks,
together with a noise level. A ratio that differs from one by less than the
noise means nothing.

```{.python .input #energy-cost-clock-effect}
%%tab pytorch
effect = d2l.clock_effect(sweep, caps=False)  # against the default clocks
```

Every lowered lock slows both workloads, and by nearly the same factor: 1.02
and 1.03 at 2,700 MHz, 1.17 and 1.19 at 2,100 MHz, 2.1 and 2.0 at 900 MHz.
(The last row of the table, the 600 MHz lock, is the one that the card
misreported. It ran at about 740 MHz.) Two things are to be read from the
table.

First, neither step follows the clock all the way. At 900 MHz, a third of
the clock that either load runs at by default, both take about twice as long
and not three times as long. A good part of each step waits for something
other than the SMs.

Second, and against what the derivation may have led us to expect, the
decode step is no more indifferent to the clock than the training step. The
derivation spoke of a step that memory bandwidth alone bounds, and this step
is not one. It takes 3.4 ms, of which reading its 1.2 GB of weights accounts
for about 1.3 ms at the copy rate of this card, about 920 GB/s
(:numref:`sec_lm_workload_hardware`). The remainder belongs to the many
small kernels of which the steps of so small a model largely consist. The
sweep therefore contains no workload that is purely bandwidth-bound, and the
statement that such a step does not notice the clock remains untested here.
Qwen3-8B at batch one would be a fairer test, since reading its weights is
most of its step. We expect a lock to slow it much less than it slows
training, and an exercise invites readers who may lock clocks to check.

The second table repeats the comparison under power caps, with the clocks
left to the card. If a cap is only a limit, a load that draws less than the
cap should not notice it. The ratios of this table are taken against its own
first row, the default limit of 450 W, measured in the same session. The
line under the table gives the reason: between two sessions of the sweep the
same setting differed by 0.3 to 0.4%, which is more than the noise of the
decode step. Compare settings that were measured together.

```{.python .input #energy-cost-cap-effect}
%%tab pytorch
caps = d2l.cap_effect(sweep)  # against the 450 W cap, run with the caps
floor = caps.attrs['decode_floor']  # lowest cap: decode within its noise
row = caps.set_index('cap W').loc[floor] if floor else None
assert floor is None or row['train x'] - 1 > row['train noise']  # E5
```

Down to a cap of 225 W the decode step does not change. It draws about 190
W, and a limit above the draw has nothing to limit. At 150 W it slows by 6%.
The training step, which draws 357 W without a cap, is untouched at 375 W,
takes 4% longer at 300 W and 21% longer at 225 W, and twice as long at 150
W. A cap is a limit and a lock is a setting. A cap slows only the workloads
that reach it, while a lock slows everything that runs on the card. Whoever
sets one lock for a machine that trains at night and serves by day has made
the usual mistake.

The table also contains the energy of a training step, if we multiply the
power by the time. At the default limit a step draws 357 W for 160 ms, which
is 57 J. At 225 W it draws 223 W for 194 ms, 43 J: a quarter less energy for
a fifth more time. The limiter holds the card near 1.9 GHz there, close to
the knee that the matrix product found. At 150 W a step takes 48 J, more
than at 225 W, since the clock has fallen far below the knee and the static
power is drawn for twice as long. The energy of a real training step has its
minimum in the middle, as that of the matrix product did. Zeus
:cite:`You.Chung.Chowdhury.2022` measures this trade of energy against time
for whole training jobs and tunes the power limit automatically.

So what should one do? If energy or a power budget is the constraint, cap
the card and leave its clock alone. For a card that serves small batches a
cap at half the default limit costs nothing that we can measure, and for one
that trains, the first 150 W below the default cost 4% of the speed.

## Energy per Token
:label:`subsec_lm_hw_energy_token`

We now divide. The energy of a token is the mean power $\bar P$ of a card
over a window, divided by its token rate $T_\textrm{gpu}$, the tokens per
second that the card produces:

$$
E_\textrm{tok} \;=\; \frac{\bar P}{T_\textrm{gpu}} .
$$
:eqlabel:`eq_lm_hw_energy_token`

In practice we integrate the trace of the power over the window and divide
by the tokens produced in it, which is what the following function does with
the trapezoid rule.

```{.python .input #energy-cost-energy-per-token-def}
%%tab pytorch
def energy_per_token(power_trace, tokens):  #@save
    """Joules per token of a traced window: the trapezoid integral of the
    samples' power (W) over their times (s), divided by the tokens
    produced over the trace's span."""
    t = np.array([s['t'] for s in power_trace])
    P = np.array([s['power_w'] for s in power_trace])
    return float(np.sum((P[1:] + P[:-1]) / 2 * np.diff(t))) / tokens
```

A trace of ten samples per second, each of them an average over one second,
invites some doubt. The card offers a second opinion. It keeps a counter of
all the energy that it has drawn, in millijoules, and we read this counter
at both ends of every window. The cells below assert that the two
measurements agree.

### Energy of a Decoded Token

We begin with decode, where the division has most to say. Recall the step
model of :numref:`sec_lm_workload_hardware`. A step serves $b$ sequences
with $L$ tokens of context each. It reads the $W$ bytes of the weights once,
and for every sequence a cache of $L k_\textrm{KV}$ bytes, where
$k_\textrm{KV}$ is the size of the cache per token. When the memory
bandwidth $\beta$ bounds the step, it lasts
$(W + b L k_\textrm{KV}) / \beta$ and yields $b$ tokens, so that

$$
E_\textrm{tok} \;=\; \frac{\bar P}{\beta}
\left(\frac{W}{b} + L k_\textrm{KV}\right).
$$
:eqlabel:`eq_lm_hw_decode_energy`

The sequences of a batch share one read of the weights, and the first term
falls as $1/b$. Each sequence reads its own cache, and the second term is a
floor that no batch lowers. The two are equal at
$b = W / (L k_\textrm{KV})$. For Qwen3-0.6B, with 1.19 GB of weights and
114,688 bytes of cache per token, this knee lies near 20 sequences at 512
tokens of context and near 5 at 2,048.

The cell measures the curve. It runs Qwen3-0.6B with random weights, which
take a GPU as long as trained ones (:numref:`sec_lm_workload_hardware`), at
batches from 1 to 128 and at both contexts. Each point is a five-second
window of steps replayed from a CUDA graph, so that no Python runs between
the kernels. One point is missing: 128 sequences of 2,048 tokens would need
30 GB of cache on a card with 24 GB. On the logarithmic axes of the plot,
expect a slope near $-1$ to the left of each knee and a flatter curve to its
right, and expect the power to change far less than the rate.

```{.python .input #energy-cost-decode-energy}
%%tab pytorch
specs = d2l.chip_specs()
chip = specs.loc['RTX 4090']
cfg_06b = d2l.hw_config('Qwen/Qwen3-0.6B')
e = d2l.decode_energy(cfg_06b, batches=2**np.arange(0, 8), L=(512, 2048))
sm = d2l.ServingModel(cfg_06b, chip)
for L in (512, 2048):
    knee = sm.weight_bytes() / (L * sm.kv_bytes_per_token())  # W = b L k_KV
    s = d2l.decode_slopes(e[e.L == L], knee)
    print(f'L = {L:,}: knee at b = {knee:.0f}; d log(J/token) / d log b '
          f'{s.below:.2f} below, {s.above:.2f} above')
    assert s.below < s.above  # E2: the curve flattens past the knee
g = e[e.L == 512].set_index('b')
assert g.power_w[64] / g.power_w[1] < 2  # E2: power less than doubles
assert g.tokens_per_s[64] / g.tokens_per_s[1] > 10  # E2: tokens/s x10+
assert np.allclose(e.j_per_token_counter, e.j_per_token, rtol=0.05)
```

At 512 tokens of context a token takes 0.67 J for a single user and 0.036 J
in a batch of 64, a nineteenth. The token rate rose 27-fold while the power
rose from 190 to 270 W, a factor of 1.4. Of all results in this section this
one matters most, and it has nothing to do with the choice of chip. The same
card, the same model and the same clock differ by more than an order of
magnitude in joules per token, depending only on how many users share a
step. For a sense of scale, a million tokens at batch one take 0.67 MJ,
enough to bring two litres of water from 20 °C to the boil. In a batch of 64
the same million tokens warm the water by four degrees.

The slopes follow the formula more closely than one might expect. To the
left of the knee the energy falls with an exponent of $-0.84$ at 512 tokens
and $-0.82$ at 2,048, and to the right with $-0.32$ and $-0.22$. Neither is
$-1$ or 0, and neither should be: :eqref:`eq_lm_hw_decode_energy` is a sum,
and near the knee both of its terms count. Averaged over the batches on
either side of the knee, the formula itself gives exponents of $-0.7$ to
$-0.8$ and of about $-0.2$. In the plot the dotted lines mark the two knees
and the dashed curves the power. The longer context flattens earlier and at
a higher level, since each of its sequences reads four times the cache.

The level is another matter. At batch one the formula accounts for about two
fifths of the measured 0.67 J, because the step of this small model is more
than a read of its weights, as the lock table showed. A fixed cost per step,
whatever its origin, is shared among the batch as the weights are, and so
the shape survives. Note also what did not happen. The curve does not
flatten because the arithmetic units fill up. For this small model that
could occur only below about 60 tokens of context (the critical context of
:numref:`sec_lm_workload_hardware`), so at our contexts its decode is bound
by bytes at every batch.

### Energy of a Training Token

Training has no batch-one problem. A training step is made as large as
memory allows, and the question is which part of the chip's peak rate it
uses. Let a model need $F_\textrm{tok}$ FLOPs per token, about $6N$ for $N$
matrix parameters plus a term for attention (:numref:`sec_scaling-laws`). A
card that achieves the fraction MFU of its peak rate $P_\textrm{peak}$, the
*model FLOPs utilization* of :numref:`sec_lm_workload_hardware`, trains
$\textrm{MFU} \cdot P_\textrm{peak} / F_\textrm{tok}$ tokens per second, and
by :eqref:`eq_lm_hw_energy_token`

$$
E_\textrm{tok} \;=\; \frac{\bar P\, F_\textrm{tok}}
{\textrm{MFU} \cdot P_\textrm{peak}} .
$$

For a given model and chip, the mean power and the MFU are all that a job
can change.

The cell trains the reference model of :numref:`sec_lm_reference_model`, a
decoder with 138 million parameters, here with random weights, on one card.
Its sequences have 4,096 tokens and come in micro-batches of two. The step
keeps master weights in fp32, computes in bf16, uses a fused AdamW, and runs
eagerly. One step has 8,192 tokens, or 32,768 accumulated over four
micro-batches. The MFU in the table counts causal attention at half and
refers to the datasheet peak of 165 TFLOP/s. The previous chapter prints its
MFU with the full attention term, so the two must not be compared without
conversion.

```{.python .input #energy-cost-train-energy}
%%tab pytorch
R = d2l.r2_config('r2').arch
tr = d2l.train_energy(R, tokens_per_step=(8192, 32768), micro_batch=2)
assert np.allclose(tr.j_per_token_counter, tr.power_w / tr.tokens_per_s,
                   rtol=0.05)  # E3: the counter's J/token is W / (tokens/s)
```

The card trains about 51,000 tokens per second at about 365 W, which is 7 mJ
per token, however the step is accumulated, at an MFU of 0.36. A million
training tokens of this model take 7 kJ, about two watt-hours. The draw is
well below the limit of 450 W. A real training step is not one large matrix
product, and this one never meets the limiter, which is why a cap of 375 W
changed nothing in the table of caps. The energy counter agrees with the
trace to within 0.1%, so the one-second averaging of the reading does no
harm over a steady window.

It is instructive to convert these numbers into joules per FLOP. At 365 W
and 0.36 of 165 TFLOP/s, the whole board, memory and fans included, spends
about 6 pJ on each useful FLOP. The matrix product at the limit, 448 W for
roughly the 160 TFLOP/s measured in :numref:`sec_lm_accelerator_design`,
comes to about 3 pJ. The energy ladder of :numref:`fig_energy_ladder` listed
3.7 pJ for a single fp32 multiplication in a 45 nm process. A whole board
now spends on a FLOP about what one bare multiplier spent then. The training
step spends twice that, because it draws four fifths of the power and
delivers little more than a third of the FLOPs.

### Power beyond the Chip

A watt delivered to a chip is more than a watt at the meter. Cooling and
power conversion take their share, and the ratio of the total power of a
facility to the power of its computing equipment is called its *power usage
effectiveness* (PUE) :cite:`Barroso.Holzle.Ranganathan.2019`. Our price
table below assumes 1.54, the average of an industry survey, so an energy
bill is the energy of the chips times about one and a half.

A second effect exists only at scale. Synchronous training makes every chip
of a job do the same thing at the same time. All compute, then all wait for
a collective (:numref:`sec_lm_collectives`), and now and then all stop for a
checkpoint. A waiting chip draws far less than a computing one: our card
moved between 64 and 448 W. When tens of thousands of chips move together,
the draw of a whole site swings in the rhythm of the training step. The
report on Llama 3 names this among the operational difficulties of its
training :cite:`Grattafiori.Dubey.Jauhri.ea.2024`, and a utility likes it
even less when the rhythm meets a critical frequency of its equipment
:cite:`Choukse.Warrier.Heath.ea.2025`. Each remedy gives something up.
Software can keep waiting chips busy with filler work, which wastes energy.
A GPU can be told to hold a floor under its draw and to change its draw only
gradually, which wastes energy as well. Storage in the rack can absorb the
swing, which takes hardware.

The opposite observation goes by the name of *energy bloat*
:cite:`Chung.Gu.Jang.ea.2024`. A step lasts as long as its slowest chain of
computations, its critical path (:numref:`sec_lm_distributed_profiling`). A
stage of a pipeline that finishes early does nothing but wait, and so do the
other chips of a job while one of them straggles. Such a computation could
have run at a lower clock and arrived just in time, with less energy and no
loss of time. The clock lock that served so poorly as one setting for a
whole machine has its use here, applied to the computations that have slack.

Emissions, finally, are energy times the carbon intensity of the electricity
that supplied it, and this intensity differs by a large factor between
places and between the hours of a day :cite:`Patterson.Gonzalez.Le.ea.2021`.
Where and when a job runs can therefore matter more for its emissions than
how efficiently it runs.

## Cost per Token
:label:`subsec_lm_hw_cost`

The price of a token is the same division with dollars in the numerator, and
the numerator needs prices. Prices are the most perishable numbers in this
book. We therefore keep every dollar figure out of the text and in a table,
in which each row is either a *quote*, read from a page on a given day, or
an *assumption*, and the cell prints the age of each row in days. By the
time you read this the quotes will be stale. Replace them and run the
section again, since the formulas will not have aged. How the rental market
works is described in :numref:`sec_cloud_instances`, with a snapshot of
prices by provider in :numref:`tab_cloud_prices`, and what to consider when
buying a machine in :numref:`sec_hardware_buyers`.

```{.python .input #energy-cost-prices}
%%tab pytorch
prices = d2l.hw_prices()
```

A rent is the median over the providers whose number stands in parentheses.
The rent of the RTX 4090 is that of a marketplace, on which owners of
consumer cards offer them by the hour. Four kinds of row are assumptions:
the price of a four-card server like the box, the cost of operating a chip,
the PUE, and the life over which a purchase is written off, 35,040 hours or
four years. Whatever we conclude from an assumption is conditional on it,
and we say so each time.

Now the division. A GPU-second costs $c_s$ dollars, the price of a GPU-hour
divided by 3,600. In that second a chip trains
$\textrm{MFU} \cdot P_\textrm{peak} / F_\textrm{tok}$ tokens, provided that
every second advances the model. On a large cluster not every second does.
Checkpoints, restarts and work that is repeated after a failure take their
share, and the fraction of the paid wall time that advances the model is
called the *goodput* $g$. A million tokens therefore cost

$$
c_\textrm{train} \;=\; 10^6\, \frac{c_s\, F_\textrm{tok}}
{\textrm{MFU} \cdot g \cdot P_\textrm{peak}} .
$$
:eqlabel:`eq_lm_hw_cost_train`

Serving needs no count of FLOPs, since :numref:`sec_lm_workload_hardware`
measured token rates directly. Let a GPU produce $T_\textrm{gpu}$ tokens per
second at its operating point, and let it serve during a fraction $u$ of the
hours that are paid for. Then

$$
c_\textrm{serve} \;=\; 10^6\, \frac{c_s}{T_\textrm{gpu}\, u} .
$$
:eqlabel:`eq_lm_hw_cost_serve`

MFU, $g$ and $u$ are three names for one thing, the part of what was paid
for that did work, and the price of a token is inversely proportional to
each of them.

```{.python .input #energy-cost-cost-defs}
%%tab pytorch
#@save
def cost_per_mtok_train(price_gpu_h, flops_per_token, p_peak, mfu,
                        goodput=1.0):
    """Dollars per million training tokens: a GPU-second costs
    price_gpu_h / 3600 and trains mfu * goodput * p_peak / flops_per_token
    tokens."""
    return 1e6 * price_gpu_h / 3600 * flops_per_token / (
        mfu * goodput * p_peak)

def cost_per_mtok_serve(price_gpu_h, tps_per_gpu, utilization=1.0):  #@save
    """Dollars per million served tokens at tps_per_gpu tokens/s while the
    GPU serves a fraction utilization of the hours it is paid for."""
    return 1e6 * price_gpu_h / 3600 / (tps_per_gpu * utilization)
```

### Cost of Training

Let us check :eqref:`eq_lm_hw_cost_train` against arithmetic that we know.
:numref:`sec_scaling-laws` estimated a training run at $6ND$ FLOPs for a
model with $N$ parameters and $D$ tokens. With $F_\textrm{tok} = 6N$, a
goodput of one and a price of one unit per GPU-hour, the formula counts
GPU-hours.

```{.python .input #energy-cost-six-nd}
%%tab pytorch
N, D, P_h100 = 1e9, 1e12, specs.loc['H100 SXM'].p16_tflops * 1e12
gpu_h = d2l.cost_per_mtok_train(1.0, 6 * N, P_h100, 0.4) * D / 1e6  # $1/h
print(f'6 N D at N = 1e9, D = 1e12, MFU 0.4, H100: {gpu_h:,.0f} GPU-hours')
```

A model with a billion parameters, trained on a trillion tokens at an MFU of
0.4, takes about 4,200 hours of an H100, whose quoted bf16 peak is 989
TFLOP/s. That is one card for half a year, or a hundred cards for less than
two days. It is a good habit to compute the GPU-hours first and the dollars
second. The hours follow from the model and the chip, and the dollars from a
price that changes every month.

The next table applies the formula to two models. Each chip enters at the
median of its rents and each MFU with its source, and the goodput is a
stated 0.9. Read the source column before the dollar column.
<!-- campaign: lm-mfu-table-v1 -->

```{.python .input #energy-cost-train-cost}
%%tab pytorch
g, g_source = d2l.training_goodput(stated=0.9)
mfu = d2l.training_mfu()
cfgs = {'reference': R, 'Qwen3-8B': d2l.hw_config('Qwen/Qwen3-8B')}
mfu['$/M tok'] = [d2l.cost_per_mtok_train(
    d2l.rent_per_hour(prices, r.chip),
    d2l.flops_per_token(cfgs[r.model], T=r.T, causal_half=True),
    specs.loc[r.chip].p16_tflops * 1e12, r.mfu, goodput=g)
    for r in mfu.itertuples()]
d2l.show_table(mfu.drop(columns='T'), digits={'mfu': 2}, width=79)
print(f'goodput g = {g:.2f} ({g_source})')
```

The five rows are of three kinds, and they do not merit the same trust. The
first row is measured: the reference model on the four cards of the box,
with the MFU of the previous chapter's run converted to the convention of
this section. It is a different run from the single-card measurement above,
with its own step configuration, and the two MFUs are not one quantity
measured twice.

The second row cannot be had at any price, because the training state of
Qwen3-8B does not fit a card with 24 GB. Its MFU of 0.71 comes from the
truncated models of :numref:`sec_lm_workload_hardware`, extended to the full
depth, and it is an upper bound, since a single card spends nothing on
communication. The row shows what the arithmetic of a consumer card would
cost if memory were no object.

The last three rows are conditional. No data-center chip was measured for
this book, and the MFU of these rows is a stated 0.4, about what the report
on Llama 3 gives for its training on H100s
:cite:`Grattafiori.Dubey.Jauhri.ea.2024`. Under this assumption, and
everything in these rows depends on it, the chip with the highest rent has
the lowest cost per token. From the A100 to the B200 the rent grows about
threefold and the peak rate sevenfold, and the cost of a token falls to less
than half. A chip should be compared by its price per FLOP that it delivers,
and its price per hour says little. Whether a B200 reaches the MFU of an
A100 on the same model is another matter, and :numref:`sec_lm_networks` gave
a reason for doubt: a faster chip makes its own links look slower.

### Cost of Serving

For serving we take three points of the frontier that
:numref:`subsec_lm_hw_frontier` measured for Qwen3-8B on one card of the box
at 2,048 tokens of context: batches of 1, 4 and 16. There the cost of a
million tokens was a number of GPU-seconds, and a rent turns it into
dollars. The card enters at its marketplace rent and at a utilization of one
half, which is our assumption. Prefill is billed separately, per token of
prompt, from the measured time to prefill a prompt of 2,048 tokens. Expect
the batch to act on the price as it acted on the energy.

```{.python .input #energy-cost-serve-cost}
%%tab pytorch
grid = d2l.hw_box_log('box-workloads', 'grid-box')
price, u = d2l.rent_per_hour(prices, 'RTX 4090'), 0.5  # u: busy half the time
points = d2l.frontier_points(grid, 'Qwen/Qwen3-8B', L=2048, batches=(1, 4, 16))
points['$/M tok'] = [d2l.cost_per_mtok_serve(price, T_gpu, u)
                     for T_gpu in points.gpu_tps]
d2l.show_table(points, digits={'user_tps': 0, 'gpu_tps': 0, '$/M tok': 2},
               headers={'user_tps': 'tok/s per user',
                        'gpu_tps': 'tok/s per GPU'}, width=79)
n, h = 2048, 0.5  # prompt tokens, prefix-cache hit rate
t_prefill = d2l.prefill_seconds(grid, 'Qwen/Qwen3-8B', n)
C_prefill = d2l.cost_per_mtok_serve(price, n / t_prefill, u)
print(f'prefill of {n:,}-token prompts: ${C_prefill:.3f} per M tokens, '
      f'${(1 - h) * C_prefill:.3f} at {h:.0%} cache hits')
```

From batch 1 to batch 16 the price of a generated token falls to about a
twelfth, while each user's stream slows from 52 to 38 tokens per second, by
about a quarter. This is the energy result again, now in dollars, and the
advice is the same: fill the batch as far as the promised latency allows.
The utilization enters as bluntly as the batch does. A GPU that serves
during half of its paid hours doubles the price of every token, and a fleet
that is sized for the peak of the day stands idle for much of the night.

The last line prices the prompt. A token of prompt costs less than a
hundredth of a generated token at batch one and about a fifteenth of one at
batch 16, because prefill is compute-bound and takes its 2,048 tokens
through the weights in a single pass. This asymmetry is the reason why
providers list separate prices for input and for output tokens. A prefix
that is found in a cache need not be prefilled at all, so a hit rate $h$
removes that fraction of the prefill cost, half of it at the 50% of the
cell. We count the loading of a cached prefix as costing nothing here.
:numref:`sec_lm_memory_tiers` weighs loading against recomputing.

The same division prices any design. For the SRAM-only chips of
:numref:`sec_lm_accelerator_design` we counted $N_c\, t_\textrm{stage}$
chip-seconds per token. Multiplied by the price of a chip-second this is the
cost of a token, provided that every one of the $N_c$ chips always has a
token to work on. An exercise works out what an idle pipeline costs.

### Owning and Renting

Should one buy the chip? An owned chip costs money in every hour of its
life, used or not: its purchase price spread over its life, its electricity
at the meter, and its operation. Per hour this is

$$
h_\textrm{own} \;=\; \frac{\textrm{purchase price}}{\textrm{life}}
\;+\; \textrm{power} \times \textrm{PUE} \times \textrm{electricity price}
\;+\; \textrm{operations} .
$$

A rented chip costs its rent $r$ in every hour in which it is used, and
nothing otherwise. If the owned chip is used during a fraction $u$ of its
hours, an hour of work on it costs $h_\textrm{own} / u$. Owning is the
cheaper choice when this is less than $r$, which is the case above the
*break-even utilization*

$$
u^* \;=\; \frac{h_\textrm{own}}{r} .
$$
:eqlabel:`eq_lm_hw_break_even`

```{.python .input #energy-cost-owned-def}
%%tab pytorch
#@save
def owned_vs_rented(capex, life_h, power_kw, pue, elec_per_kwh, ops_per_h,
                    rent_per_h):
    """Owning costs h_own per hour, used or not (capex over its life, power
    at the wall, operations); renting costs rent_per_h per used hour. Owning
    is cheaper above the utilization u* = h_own / rent_per_h.
    owned_per_used_h is h_own, the cost of an owned hour of work at full
    use (h_own / u at utilization u)."""
    h_own = capex / life_h + power_kw * pue * elec_per_kwh + ops_per_h
    return dict(owned_per_used_h=h_own, u_star=h_own / rent_per_h)
```

The cell evaluates $u^*$ for two chips. One is a card of the box, at a
quarter of the assumed price of a four-card server, against its marketplace
rent. The other is an H100, at a quoted purchase price per GPU, which is the
midpoint of a wide range, against the median of its on-demand rents. The
calculation is deliberately simple, and three of its simplifications should
be named. It charges the rated power in every hour, used or not, although an
idle card draws a fraction of it, as our first table showed. It leaves out
the host, whose processors, memory and fans draw a good part of the power of
a server. And it knows neither a resale value nor a cost of capital.

To see how far the answer can be trusted, the cell moves the inputs by up to
30%. The interval comes from 10,000 draws in which all seven inputs vary
independently and uniformly. The plot, called a tornado plot for its shape,
moves one input at a time, and its hatched bars are assumptions.

```{.python .input #energy-cost-owned-rented}
%%tab pytorch
inputs = d2l.owned_inputs(prices, specs)  # the seven inputs per chip
for name, x in inputs.items():
    u_star = d2l.owned_vs_rented(**x)['u_star']
    lo, hi = d2l.u_star_interval(x, rel=0.3, draws=10_000, seed=0)
    print(f'{name}: u* = {u_star:.2f}, 90% of draws in {lo:.2f}-{hi:.2f}')
d2l.plot_tornado(inputs, rel=0.3)
```

An H100 bought at the table's price breaks even at a utilization of 0.24,
with 90% of the draws between 0.17 and 0.37. A card of the box breaks even
at 0.69, and its interval runs from 0.48 to 1.05. A value above one means
that owning never pays, however busy the card is. The two results have one
cause. By our rows the marketplace rents out an RTX 4090 at about one and a
half times what an owned hour of it costs, and on-demand providers rent out
an H100 at about four times. At marketplace rents a consumer card may not be
worth owning for its arithmetic alone, whereas a data-center card that is
busy for more than two fifths of its hours is cheaper to own than to rent on
demand, if the assumptions hold.

In both plots the rent leads. This is a property of the formula and tells us
nothing about the data: $u^*$ is inversely proportional to $r$, whereas each
of the other inputs moves only its own share of $h_\textrm{own}$. The order
of the remaining bars is data. For the card of the box the three inputs of
the electricity bill come next, ahead of the purchase. For the H100 the life
and the purchase price come next, and the electricity comes last. A consumer
card is cheap to buy and costly to feed, and for a data-center card it is
the other way round.

Several of the wide bars are hatched. The life of four years and, for the
box, the price of the server and a PUE that was surveyed in data centers are
assumptions, and a reader who knows better values should use them. One input
is missing from the plot because it is yours: the utilization itself.
Estimate how many hours of a week your chip would work before you buy it,
and then distrust the estimate. Most of us are optimists about our own
utilization.

Calculators of this kind tend to fail by a factor of 3,600 or of a million,
in the conversion of hours or of tokens. The library therefore runs the
three functions once on arguments that carry their units and prints what
comes out.

```{.python .input #energy-cost-units}
%%tab pytorch
d2l.check_cost_units()
```

The functions return dollars per token and per hour, and a pure number for
$u^*$, as the formulas claim.

Every dollar figure for a data-center chip in this section stands on two
numbers that we did not measure: the MFU that a model reaches when its work
is divided among many chips, and the fraction of the wall time that advances
it. On a single card the first is measured in a minute and the second is
close to one. What becomes of both when thousands of chips must agree on
every step is the subject of :numref:`chap_lm_parallelism`.

## Summary

The energy of a token is the power of a chip divided by its token rate, and
its price is the price of a chip-hour divided by the same rate, so
utilization sets both before the choice of chip does. The power of a card is
far from constant: ours draws 64 W with an open context, about 190 W
decoding for one user and its limit of 450 W only on a large matrix product,
and its least energy per FLOP lies at the knee of its power curve near 2.1
GHz and not where a cubic model puts it. A power cap slows only the loads
that reach it, whereas a clock lock slows every load, decode included.
Batching lowers the energy of a decoded token nineteenfold between batches
of 1 and 64, and a training token of the reference model takes about 7 mJ at
an MFU of 0.36. A million tokens cost
$10^6 c_s F_\textrm{tok} / (\textrm{MFU} \cdot g \cdot P_\textrm{peak})$ to
train and $10^6 c_s / (T_\textrm{gpu} u)$ to serve, and owning is cheaper
than renting above the utilization $h_\textrm{own} / r$, which by our dated
rows is about a quarter for an H100 and about two thirds, with a wide
interval, for a consumer card. The rows for data-center chips rest on an
assumed MFU and an assumed goodput.

## Exercises

1. **A pipeline of SRAM chips.** :numref:`sec_lm_accelerator_design` laid a
   model out on $N_c$ SRAM-only chips, through which a token passes in turn
   and spends a time $t_\textrm{stage}$ in each. Let every chip draw $p$
   watts whether or not it holds a token, and let a chip-second cost $c$
   dollars.
    1. With a single user, one token is in the pipeline at any time. Derive
       the energy and the price of a token.
    1. With a full pipeline every chip holds a token. Derive both again. By
       which factor do the two cases differ?
    1. Qwen3-8B occupied 90 such chips. How many concurrent streams does the
       design need to come within a factor of two of its best energy per
       token? Compare this with the 17 sequences that fill an RTX 4090 at
       2,048 tokens of context. Which of the two designs depends more on
       being busy?
   :exlabel:`ex_lm_hw_energy-sram`

1. **Electricity against purchase.**
    1. Derive the price of electricity at which the energy that a chip draws
       at its rated power over its life costs as much as the chip itself.
    1. Evaluate this price for the two chips of the tornado plot from the
       inputs that `d2l.owned_inputs(prices, specs)` returns. For which of
       them does the electricity row of the price table lie above it? Relate
       your answer to the order of the bars in the two plots.
    1. The calculation charges the rated power in every hour. Repeat it for
       a card of the box that decodes for one user all its life, with the
       power from the first table of this section. How does its break-even
       utilization change?
   :exlabel:`ex_lm_hw_energy-lifetime`

1. **Power laws with a linear term.**
    1. Let $P(f) = P_s + a f + k f^3$. Show that the clock of least energy
       per unit of compute-bound work is still that of
       :eqref:`eq_lm_hw_f_star`, and say in words why the linear term cannot
       move it.
    1. Let the voltage be constant below a clock $f_v$, so that
       $P(f) = P_0 + a f$ there, and let the power follow $P_s + k f^3$
       above $f_v$. Under which condition on $P_s$, $k$ and $f_v$ is the
       least energy per unit of work at $f_v$?
    1. A step spends a time $t_m$ that does not depend on the clock and a
       time $w / f$ that does. Write its energy under
       :eqref:`eq_lm_hw_power_model` and show that its energy-optimal clock
       lies below $f^*$. Where does the optimum go as $w \to 0$, and what
       stops a real chip from following it there?
   :exlabel:`ex_lm_hw_energy-linear-term`

1. [code] **Your card at rest and at its limit.** Sample the power, the SM
   clock and the clock-event reasons of your GPU ten times per second with
   `nvidia-smi --query-gpu=power.draw,clocks.sm,clocks_event_reasons.active --format=csv -lms 100`,
   first while a process holds an open CUDA context and then while it
   multiplies two bf16 matrices with 8,192 rows and columns in a loop.
    1. Compare both draws with the power limit that `nvidia-smi -q -d POWER`
       reports. Does the product reach the limit, and which reason does the
       card give?
    1. Does your card report an average or an instantaneous power? Query
       `power.draw.instant` beside `power.draw` during the first second of
       the product to find out.
    1. Turn your samples into the list that `d2l.energy_per_token` expects,
       compute the energy per FLOP of the product, and compare it with the 3
       pJ of our card.
   :exlabel:`ex_lm_hw_energy-own-card`

1. **Energy from the two tables.** For every row of the table of locks and
   of the table of caps, multiply the power of the training step by its
   time.
    1. At which lock and at which cap is the energy of a step least? Do the
       two minima agree in their clock and in their energy?
    1. A job rents the card by the hour and pays for its electricity in
       addition. Write the cost of a training step as a function of the
       rent, the price of electricity, the PUE, the power and the time. With
       the rows of the price table, does a cap of 225 W lower or raise the
       cost of a step? At which ratio of the hourly electricity cost to the
       rent does the answer change?
    1. Answer the previous part for the owner of the card, for whom the
       hour is paid whether the card works or not.
   :exlabel:`ex_lm_hw_energy-tables`

1. [code] **The power swing of a synchronous loop.** Write a loop that
   alternates 100 ms of training steps with 100 ms of sleep, the sleep
   standing in for the wait on a collective, and sample the power 100 times
   per second with `-lms 10`. The sensor may update less often than you
   sample it; report the rate that you observe.
    1. What is the amplitude of the swing in `power.draw.instant`, and how
       much of it does the one-second average `power.draw` show?
    1. Fill the sleep with a matrix product whose result is thrown away.
       Which share of the sleep must the filler work occupy to keep the
       swing below 50 W, and by how much does it raise the energy per
       training token?
    1. A site runs 10,000 such cards in step. State the swing of the site
       for your loop with and without the filler work. What would storage in
       the rack have to know about the job in order to absorb the swing
       instead?
   :exlabel:`ex_lm_hw_energy-swing`

1. **MFU, FLOPs and conventions.**
    1. Show that $c_\textrm{train}$ depends on the model only through its
       measured token rate when the MFU and $F_\textrm{tok}$ are computed
       with the same count of FLOPs. Why does
       :eqref:`eq_lm_hw_cost_train` go through the MFU at all?
    1. An MFU that was computed with the full attention term is inserted
       into :eqref:`eq_lm_hw_cost_train` together with an $F_\textrm{tok}$
       that counts causal attention at half. For the reference model `R` of
       this section, compute `d2l.flops_per_token(R, T=R.T)` with and
       without `causal_half=True` and state the factor by which the cost
       comes out wrong.
    1. Check the units of both cost formulas by hand. Then name a mistake in
       a cost calculator that a check of units such as
       `d2l.check_cost_units()` cannot catch.
   :exlabel:`ex_lm_hw_energy-conventions`

1. **The price of a request.** A request has $n$ tokens of prompt, of which
   a fraction $h$ is found in a prefix cache, and generates $m$ tokens.
    1. Write its price at batch $b$ from the serving table and the prefill
       line of this section.
    1. At batch 16 and without a cache, at which ratio $n / m$ does the
       prompt cost as much as the answer? What does a hit rate of 0.9 do to
       this ratio?
    1. An agent sends 50 requests in one session, each with the whole
       history as its prompt and a short answer. Which of the two prices
       dominates its bill, and which measure of this section lowers the bill
       most?
   :exlabel:`ex_lm_hw_energy-request`

1. [code] **A sweep of your own.** This exercise needs the right to lock
   clocks on a card that nobody else uses.
    1. Run `d2l.hw_clock_sweep` with the workload `'matmul-8192'` over the
       clocks that your card supports, fit the result with `d2l.dvfs_fit`
       and plot it with `d2l.plot_dvfs`. Does the power curve of your card
       have a knee, and is the least energy per FLOP at the knee or at
       $f^*$?
    1. At three of the locks, time a decode step for one user of the largest
       model whose weights fit your card. By how much does it slow, compared
       with the matrix product? Does the result agree with our expectation
       for a step that is mostly a read of the weights?
    1. From your measurements, choose a power cap for a card that trains at
       night and serves single users by day, and justify it.
   :exlabel:`ex_lm_hw_energy-sweep`

<!-- slides -->

::: {.slide}
::: {.cover}
[Dive into Deep Learning · §22.8]{.kicker}

Energy, Power and Cost<br>**static and dynamic power · the energy-optimal clock · caps and locks · joules per token · dollars per token · owning or renting**
:::
:::

::: {.slide title="A Chip Is Paid by the Hour and Used by the Token"}
[The question]{.kicker}

Every result so far was a time, and nobody is billed in milliseconds. A chip
draws its watts and costs its dollars whether or not it has work, so one
division gives both costs of a token, and utilization sets both.

| cost of a token | numerator | denominator | what a job can change |
|---|---|---|---|
| energy, J | power of the chip, W | tokens per second | clock, power limit, batch, MFU |
| price | price of a chip-hour | tokens per hour | batch, MFU, goodput, utilization |
:::

::: {.slide title="Static and Dynamic Power"}
[The power of a chip]{.kicker}

- **Static power $P_s$:** leakage, memory, fans and regulator losses, drawn
  whether or not anything is computed.
- **Dynamic power:** a switching gate moves a charge proportional to the
  voltage $V$ through that voltage, at the rate of the clock $f$, so it is
  proportional to $V^2 f$.
- **Voltage and frequency scaling:** a lower clock permits a lower voltage.
  If the voltage follows the clock, power grows as the cube:

$$P(f) = P_s + k f^3$$

::: {.d2l-note .warn}
A datasheet's TDP is a cooling budget and a limit. A power limiter lowers
clock and voltage when a load would exceed it. What a load draws has to be
measured.
:::
:::

::: {.slide title="One Card at Rest, at Work and at Its Limit"}
[Measured: 10 s windows, power read at 10 Hz]{.kicker}

An open context, Qwen3-0.6B decoding for one user, and a bf16 product of two
8,192 by 8,192 matrices, on one RTX 4090 with a limit of 450 W.

@!energy-cost-idle-and-peak

::: {.d2l-note}
Decoding for one user draws less than half the limit. Only the product
reaches it, and there the limiter ("SW power cap") holds the clock 255 MHz
below that of the light load: under a heavy load the power limit chooses the
clock.
:::
:::

::: {.slide title="The Energy-Optimal Clock"}
[Derivation for a compute-bound kernel]{.kicker}

- **Rate** proportional to the clock, so the energy per unit of work is
  proportional to $P(f) / f = P_s / f + k f^2$.
- **Static share** $P_s / f$ falls as the clock rises: an operation that
  finishes sooner carries less of the static power.
- **Dynamic share** $k f^2$ grows with the clock.

$$f^* = \left(\frac{P_s}{2k}\right)^{1/3}, \qquad P(f^*) = \tfrac{3}{2} P_s$$

::: {.d2l-note .rule}
At $f^*$ the dynamic power is half the static power. Invented example: 80 W
static and 300 W at 1.4 GHz give $f^* = 0.79$ GHz and 1.4 times the work per
joule, at 57% of the rate.
:::
:::

::: {.slide title="A Sweep of Locked Clocks on One Card"}
[Measured: nine locks from 600 to 3,000 MHz, a bf16 matrix product]{.kicker}

::: {.cols .vc}
::: {.col}
- **Fit:** $P_s = 168$ W and $k = 16.2$ W/GHz$^3$, so $f^* = 1.73$ GHz
  (dotted).
- **Measured:** the least energy per FLOP (star) is at the 2.10 GHz lock,
  more than one step above $f^*$.
- **Shape:** the power is a straight line up to 2.1 GHz and 1.8 times as
  steep above. The minimum sits at this knee, and the curve of work per
  joule is nearly flat around it.
:::

::: {.col .fig}
@!energy-cost-dvfs[out=2]
:::
:::
:::

::: {.slide title="A Voltage Floor Puts the Minimum at the Knee"}
[A reading of the power curve; the voltage was not measured]{.kicker}

The cubic law assumes that the voltage follows the clock all the way down.
Below some voltage a circuit stops working, and then only the clock can fall.

| regime | power | energy per unit of work | consequence |
|---|---|---|---|
| voltage at its floor | $P_0 + a f$ | $P_0 / f + a$, falling with $f$ | faster is more efficient |
| voltage rising with the clock | $P_s + k f^3$ | $P_s / f + k f^2$, rising beyond $f^*$ | slower is more efficient |
| the knee between the two | bends upward | least | run a compute-bound load here |
:::

::: {.slide title="The Instrument Needs Checking Too"}
[What the sweep printed]{.kicker}

@!energy-cost-dvfs[out=1]

::: {.d2l-note .warn}
The two highest locks ran at 2.56 GHz, since the power limit undercuts a
lock. At the lowest lock the card reported 600 MHz and computed at the rate
of 0.74 GHz. On an A100 the sweep is not run yet: we expect its least energy
at the knee of its own power curve.
:::
:::

::: {.slide title="A Clock Lock Slows Training and Decode Alike" layout="code"}
[Measured: step time against the default clocks]{.kicker}

A training step of the 138M reference model and a decode step of Qwen3-0.6B
for one user, at each lock.

@!energy-cost-clock-effect

::: {.d2l-note}
At a third of the clock both take about twice as long. This decode step is
3.4 ms, of which the read of the weights is about 1.3 ms: it is not purely
bandwidth-bound, and the sweep has no load that is.
:::
:::

::: {.slide title="A Power Cap Slows Only the Load That Reaches It"}
[Measured: caps at the default clocks, against the 450 W row]{.kicker}

@!energy-cost-cap-effect

::: {.d2l-note .rule}
A cap is a limit and a lock is a setting. Decode for one user draws about
190 W and is unchanged down to a cap of 225 W. Training draws 357 W and takes
4% longer at 300 W and 21% longer at 225 W.
:::
:::

::: {.slide title="Energy of a Training Step under a Cap"}
[Power times time, from the table of caps]{.kicker}

The energy has its minimum in the middle. At 225 W the limiter holds the
card near 1.9 GHz, close to the knee. If energy or a power budget binds, cap
the card and leave the clock alone.

| cap | power | step | energy per step | against 450 W |
|---|---|---|---|---|
| 450 W (default) | 357 W | 160 ms | 57 J | |
| 300 W | 297 W | 166 ms | 49 J | 14% less |
| 225 W | 223 W | 194 ms | 43 J | 24% less, 21% slower |
| 150 W | 151 W | 321 ms | 48 J | 15% less, twice as slow |
:::

::: {.slide title="Energy per Token: Power over Token Rate"}
[Definition and measurement]{.kicker}

$$E_\textrm{tok} = \frac{\bar P}{T_\textrm{gpu}}$$

@-energy-cost-energy-per-token-def

::: {.d2l-note}
The trace is integrated over a window and divided by the tokens produced in
it. The card's own energy counter, read at both ends of every window, is a
second opinion: the two agree within 0.1% on a training step.
:::
:::

::: {.slide title="Decode: A Batch Shares One Read of the Weights"}
[Qwen3-0.6B on one RTX 4090, contexts of 512 and 2,048 tokens]{.kicker}

::: {.cols .vc}
::: {.col}
$$E_\textrm{tok} = \frac{\bar P}{\beta}\left(\frac{W}{b} + L k_\textrm{KV}\right)$$

- **Shared term** $W / b$: the weights are read once per step.
- **Floor** $L k_\textrm{KV}$: every sequence reads its own cache.
- **Knee** at $b = W / (L k_\textrm{KV})$: about 20 sequences at 512 tokens
  and 5 at 2,048 (dotted). The power (dashed) rises far less than the rate.
:::

::: {.col .fig}
@!energy-cost-decode-energy[out=2]
:::
:::
:::

::: {.slide title="Decode in Numbers: A Nineteenth of the Joules"}
[Measured]{.kicker}

@!energy-cost-decode-energy[out=1]

::: {.d2l-note}
From batch 1 to 64 the rate rises 27-fold and the power 1.4-fold. A million
tokens at batch one take 0.67 MJ, which boils two litres of water; at batch
64 they warm it by four degrees. Same card, same model, same clock.
:::
:::

::: {.slide title="Training: 7 mJ per Token at an MFU of 0.36"}
[The reference model, 138M parameters, on one card]{.kicker}

$$E_\textrm{tok} = \frac{\bar P\, F_\textrm{tok}}{\textrm{MFU} \cdot P_\textrm{peak}}$$

@!energy-cost-train-energy

::: {.d2l-note}
About 365 W, well below the limit: a real step is not one large product.
The board spends about 6 pJ per useful FLOP, against about 3 pJ for the
matrix product at the limit.
:::
:::

::: {.slide title="Power beyond the Chip"}
[From the card to the building; directions only]{.kicker}

| effect | what happens | consequence or remedy |
|---|---|---|
| PUE | cooling and power conversion draw on top of the chips | the bill is chip energy times about 1.5 (assumed 1.54) |
| power swing | all chips compute, then all wait for a collective | filler work, a floor on GPU draw, storage in the rack |
| energy bloat | computations off the critical path finish early and wait | run them at a lower clock, at no cost in time |
| carbon | energy times the carbon intensity of the grid | where and when a job runs matters |
:::

::: {.slide title="Dollars per Million Tokens"}
[The same division with a price in the numerator]{.kicker}

- **A GPU-second** costs $c_s$, the price of a GPU-hour over 3,600.
- **Goodput $g$:** the fraction of paid wall time that advances the model.
- **Utilization $u$:** the fraction of paid hours in which a GPU serves.

$$c_\textrm{train} = 10^6\, \frac{c_s\, F_\textrm{tok}}{\textrm{MFU} \cdot g \cdot P_\textrm{peak}}, \qquad c_\textrm{serve} = 10^6\, \frac{c_s}{T_\textrm{gpu}\, u}$$

::: {.d2l-note .rule}
MFU, $g$ and $u$ are three names for the part of what was paid for that did
work. Check with $F_\textrm{tok} = 6N$: a billion parameters and a trillion
tokens at an MFU of 0.4 take about 4,200 H100-hours.
:::
:::

::: {.slide title="A Dated Price Table" layout="tall-output"}
[Quotes and assumptions, each with its age in days]{.kicker}

No price is quoted outside this table. Replace the rows and run again.

@!energy-cost-prices
:::

::: {.slide title="Training Cost Is Conditional on MFU and Goodput"}
[Computed from the price table]{.kicker}

@!energy-cost-train-cost

::: {.d2l-note .warn}
Row 1 is measured. Row 2 cannot be run: the state of Qwen3-8B does not fit
24 GB. Rows 3 to 5 assume an MFU of 0.4; under it the chip with the highest
rent has the lowest cost per token (rent 3 times, peak rate 7 times).
:::
:::

::: {.slide title="Serving Cost along the Frontier"}
[Qwen3-8B on one RTX 4090, 2,048 tokens of context, utilization 0.5]{.kicker}

@!energy-cost-serve-cost

::: {.d2l-note}
From batch 1 to 16 a generated token costs a twelfth and each stream slows
by a quarter. A prompt token costs less than a hundredth of a generated one
at batch one, and a cache hit removes it altogether.
:::
:::

::: {.slide title="Owning or Renting: Break-Even Utilization"}
[Inputs moved by 30%, one at a time]{.kicker}

::: {.cols .vc}
::: {.col}
$$u^* = \frac{h_\textrm{own}}{r}$$

- **$h_\textrm{own}$:** purchase over life, plus electricity at the meter,
  plus operations, per hour, used or not.
- **$r$:** the rent of a used hour. Owning is cheaper above $u^*$.
- **Rent leads** both plots by construction. The order of the other bars is
  data. Hatched bars are assumptions.
:::

::: {.col .fig}
@!energy-cost-owned-rented[out=2]
:::
:::
:::

::: {.slide title="Cheap to Buy or Cheap to Run"}
[Break-even utilization with its interval over 10,000 draws]{.kicker}

@!energy-cost-owned-rented[out=1]

| | RTX 4090 of the box | H100 SXM |
|---|---|---|
| rent over the cost of an owned hour | about 1.5 (marketplace) | about 4 (on demand) |
| widest bars after the rent | PUE, power, electricity | life, purchase price |
| reading | cheap to buy, costly to run: owning may never pay | costly to buy, cheap to run: owning pays if busy two fifths of the time |
| rests on | assumed server price, PUE, life | assumed life and operations |
:::

::: {.slide title="Check: Clocks, Joules and Break-Even"}
[Check]{.kicker}

1. A chip draws 100 W of static power and 500 W at 2 GHz under the cubic
   model. Find $f^*$, the power there, and the gain in work per joule.
2. A card draws 250 W while it decodes 5,000 tokens per second in a batch.
   What does a million tokens take, in joules and in watt-hours?
3. An owned hour costs a quarter of the rent. Above which utilization is
   owning cheaper, and where does it move when the rent halves?

::: {.fragment .fade-up}
::: {.d2l-note}
**Answers.** (1) $k = 400 / 8 = 50$ W/GHz$^3$, $f^* = 1$ GHz, 150 W, and
$(1/150) / (2/500) \approx 1.7$ times the work per joule.
(2) 0.05 J per token: 50 kJ, about 14 Wh.
(3) $u^* = 0.25$, and 0.5 at half the rent.
:::
:::
:::

::: {.slide title="Summary: What a Token Costs"}
[Takeaways]{.kicker}

| question | answer | in numbers |
|---|---|---|
| What does a card draw? | between idle and its limit, by load | 64 W, 193 W, 448 W of 450 W |
| Where is the least energy per FLOP? | at the knee of the power curve | 2.10 GHz; the cubic says 1.73 GHz |
| Cap or lock? | a cap slows only loads that reach it | decode unchanged to 225 W, training 21% slower |
| What sets joules per decoded token? | the batch | 0.67 J at batch 1, 0.036 J at batch 64 |
| What sets joules per training token? | power over MFU | 7 mJ at an MFU of 0.36 |
| What sets the price of a token? | chip-hour price over tokens per hour | a twelfth from batch 1 to 16 |
| When does owning pay? | above $u^* = h_\textrm{own} / r$ | 0.24 for an H100, 0.69 for an RTX 4090 |
:::
