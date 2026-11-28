#!/usr/bin/env python3
"""CPU tests for sec_lm_budgets (chapter_lm-pretraining/budgets.md and
budgets-lib.md): the page's optimum cells (the root at no demand equals the
closed form of eq_chinchilla_optimum; N* falls with demand; the plan's
smallest case 15.3B / 11.5B / 6.5B and 79 / 143 / 600 tokens per
parameter; the lifetime-optimal ratio grows with demand under both fits);
`lifetime_cost` at no demand is 6ND; the roofline at batch 1 equals
W / (N w + c k); `effective_tokens` at one epoch and its derivative;
`fit_law` recovers noiseless exponents, and a warm-started refit reaches
the minimum of the full search (the L-BFGS-B tolerance regression);
`huber_objective`'s gradient against finite differences; the optimum of a
fit with a tiny exponent raises no overflow, and the ladder-optimum cell's
feasibility test; the ladder label (`show_ladder_label`, the "no verdict"
and plateau lines of a simulated ladder; a committed ladder without plateau
points is refused); `fmt_power` and `fmt_sig`; the decode harness stops
when it is not faster than Hugging Face eager decode; the
static decode step equals `forward_cached` (PackedGPT and Qwen3GPT with
QK-norm); `decode_shapes` (r2's 18,432 cache bytes per token and
138,440,448 parameters); the pending `decode_rates` result; the anatomy
of a batch-1 step (fix pass F50): the copy bandwidth counts read and write
bytes (2 x buffer) on fixed numbers, the page's two-term model on fixed
numbers with its two tables (12 lines, at most 80 columns), the kernel
census on a recorded profiler trace, the dedicated-decoder row `not
measured` without a vLLM environment and its subprocess protocol (mocked),
a timed-out or failing engine costing its own row only, the process group
killed whole on a timeout and after an exit (real subprocesses), the
regeneration's vLLM preflight (pinned version, D2L_VLLM=none), the vLLM
driver run against a stub vLLM (its result and engine mode), models out of
size order refused, and no page or artifact name reads the replaced
`lm-decode-rates-v1`; the simulated
ladder (the twelve planned points) and a committed ladder table;
`training_rate` from a log and while pending; the regeneration job
against the page's literals; the whole page on the pending path (output
at most 15 lines per cell and 100 columns, cells 12-17 under 90 s); and
the fit cells on an ill-identified ladder (like the smoke run's) under
90 s at the spec's fallback of 500 resamples.
"""
import contextlib
import io
import math
import os
import re
import textwrap
import time
import unittest
from unittest import mock

import matplotlib
matplotlib.use('Agg')
import numpy as np
import pandas as pd
import torch

from d2l import torch as d2l


def uncommitted():
    """d2l.DATA_HUB without chapter 21's results: the state before a
    campaign's result is registered (the tests of pending and regeneration
    paths must not depend on which results run A has committed)."""
    keys = {key for key, _ in d2l.PRETRAIN_ARTIFACTS.values()}
    return mock.patch.object(d2l, 'DATA_HUB', {
        k: v for k, v in d2l.DATA_HUB.items() if k not in keys})

torch.set_num_threads(min(8, torch.get_num_threads()))

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CHAPTER = os.path.join(ROOT, 'chapter_lm-pretraining')
PAGE = os.path.join(CHAPTER, 'budgets.md')
C1 = {'reference-run', 'ladder', 'ladder-evals', 'reference-evals', 'inst-t2'}


def page_cells():
    with open(PAGE) as f:
        src = f.read()
    return dict(re.findall(r'```\{\.python \.input #([^}]*)\}\n'
                           r'%%tab pytorch\n(.*?)```', src, re.S))


def run_cells(names, ns):
    with contextlib.redirect_stdout(io.StringIO()) as out:
        for name in names:
            exec(page_cells()[name], ns)
    return out.getvalue()


def math_ns():
    ns = {}
    run_cells(['budgets-imports', 'budgets-imports-extra', 'budgets-opening',
               'budgets-solve-optimum'], ns)
    return ns


FIT_FIRST = 'budgets-fitting-the-chinchilla-form-1'  # law, huber_objective
FIT_CELLS = [FIT_FIRST, 'budgets-fit-law',
             'budgets-fitting-the-chinchilla-form-2', 'budgets-recovery',
             'budgets-intervals', 'budgets-withheld', 'budgets-plateau',
             'budgets-ladder-optimum']  # spec cells 12-17


def fit_ns():
    ns = math_ns()
    run_cells([FIT_FIRST, 'budgets-fit-law'], ns)  # law, fit_law
    return ns


@contextlib.contextmanager
def in_chapter():
    old = os.getcwd()
    os.chdir(CHAPTER)
    try:
        yield
    finally:
        os.chdir(old)


def qwen_configs_cached():
    try:
        with in_chapter():
            d2l.decode_shapes(['Qwen/Qwen3-0.6B'])
        return True
    except Exception:  # noqa: BLE001 (offline and not cached)
        return False


class OptimumTest(unittest.TestCase):
    def test_closed_form_and_monotone(self):
        ns = math_ns()
        solve, train_opt = ns['solve_optimum'], ns['train_optimum']
        for fit in ns['FITS'].values():
            N0, D0 = solve(2.0, 0, *fit)
            N_c, D_c = train_opt(6 * N0 * D0, *fit)
            self.assertLess(abs(N0 / N_c - 1), 1e-8)
            self.assertLess(abs(D0 / D_c - 1), 1e-8)
            Ns = [solve(2.0, x, *fit)[0] for x in np.logspace(9, 16, 15)]
            self.assertTrue(np.all(np.diff(Ns) < 0))
            E, A, B, alpha, beta = fit
            N_min = (A / (2.0 - E)) ** (1 / alpha)
            near = [solve(2.0, x, *fit)[0] / N_min for x in (1e16, 1e18,
                                                              1e20)]
            self.assertTrue(near[0] > near[1] > near[2] > 1)  # toward N_min
            self.assertLess(near[2], 1.05)

    def test_smallest_case(self):  # the plan's numbers, Hoffmann, loss 2.0
        ns = math_ns()
        got = [ns['solve_optimum'](2.0, x, *ns['FITS']['Hoffmann'])
               for x in (0, 1e12, 1e13)]
        self.assertEqual([round(N / 1e9, 1) for N, _ in got],
                         [15.3, 11.5, 6.5])
        self.assertEqual([round(D / N) for N, D in got], [79, 143, 600])

    def test_foc_holds_at_root(self):
        ns = math_ns()
        E, A, B, alpha, beta = ns['FITS']['Besiroglu']
        N, D = ns['solve_optimum'](2.0, 1e12, E, A, B, alpha, beta)
        a, b = A * N ** -alpha, B * D ** -beta
        self.assertAlmostEqual(E + a + b, 2.0, places=10)
        self.assertAlmostEqual(alpha * a / (beta * b * (1 + 1e12 / (3 * D))),
                               1.0, places=8)
        # the root minimizes the lifetime cost along the contour
        cost = ns['lifetime_cost']
        for f in (0.98, 1.02):
            n = N * f
            d = (B / (2.0 - E - A * n ** -alpha)) ** (1 / beta)
            self.assertGreater(cost(n, d, 1e12), cost(N, D, 1e12))

    def test_lifetime_cost_no_demand(self):
        ns = math_ns()
        self.assertEqual(ns['lifetime_cost'](3e9, 7e10, 0), 6 * 3e9 * 7e10)

    def test_opening_numbers(self):
        out = run_cells(['budgets-imports', 'budgets-imports-extra',
                         'budgets-opening'], {})
        self.assertIn('reference model: 138M parameters, 3.15B tokens, '
                      '22.7 tokens per parameter', out)
        self.assertIn('Llama 3 8B: ≈ 15T tokens / 8.0B ≈ 1,875 per '
                      'parameter', out)
        self.assertEqual(len(out.splitlines()), 3)

    def test_ratio_band_cell(self):
        ns = math_ns()
        out = run_cells(['budgets-optimum-checks', 'budgets-ratio-band'], ns)
        self.assertIn('N* decreasing in demand: True', out)
        self.assertRegex(out, r'every D_inf up to \d×10\^1\d$')
        d2l.plt.close('all')


class RooflineAndRepeatTest(unittest.TestCase):
    def test_roofline_batch_one(self):
        ns = math_ns()
        code = page_cells()['budgets-decode-roofline']
        exec(code[:code.index('arch = cfg.arch')], ns)
        N, w, k, c = 138e6, 2, 18_432, 1024
        self.assertAlmostEqual(ns['decode_roofline'](N, w, k, c, 1),
                               ns['BW'] / (N * w + c * k), places=6)
        big = ns['decode_roofline'](N, w, k, c, 4096)  # compute-bound
        self.assertLessEqual(big, ns['PEAK'] / (2 * N) * (1 + 1e-12))

    def test_effective_tokens(self):
        self.assertEqual(d2l.effective_tokens(5.0, 1.0), 5.0)
        E, h = np.array([2.0, 7.0, 30.0]), 1e-6
        fd = (d2l.effective_tokens(1.0, E + h) - d2l.effective_tokens(
            1.0, E - h)) / (2 * h)
        np.testing.assert_allclose(fd, np.exp(-(E - 1) / 15.4), atol=1e-6)
        out = run_cells(['budgets-imports', 'budgets-imports-extra',
                         'budgets-repeated-data'], {})
        self.assertIn("marginal value dD'/dE at epoch 4 / 16 / 40: 0.82 / "
                      '0.38 / 0.08 of a fresh epoch', out)
        d2l.plt.close('all')


class FitLawTest(unittest.TestCase):
    def setUp(self):
        plan = d2l._ladder_plan()
        pts = plan[plan['finished']]
        self.N = pts['N'].to_numpy(float)
        self.D = pts['tokens'].to_numpy(float)
        self.truth = d2l.HOFFMANN_FIT

    def test_noiseless_recovery(self):
        ns = fit_ns()
        L = ns['law'](self.N, self.D, *self.truth)
        got = ns['fit_law'](self.N, self.D, L)
        np.testing.assert_allclose(got, self.truth, rtol=2e-3)

    def huber(self, ns, p, L):
        r = np.log(L) - np.log(ns['law'](self.N, self.D, *p))
        return float(np.sum(ns['special'].huber(1e-3, r)))

    def test_warm_start_converges(self):
        """Regression: with scipy's default tolerances a warm start stopped
        after a few iterations near its start, so refits from the truth
        'recovered' it on every noise draw."""
        ns = fit_ns()
        for seed in (0, 2, 9):
            rng = np.random.default_rng(seed)
            L = ns['law'](self.N, self.D, *self.truth) + rng.normal(
                0, 0.01, len(self.N))
            full = ns['fit_law'](self.N, self.D, L)
            warm = ns['fit_law'](self.N, self.D, L, init=self.truth)
            self.assertLess(self.huber(ns, warm, L),
                            self.huber(ns, self.truth, L) * 0.95)
            self.assertLess(abs(self.huber(ns, warm, L)
                                / self.huber(ns, full, L) - 1), 0.01)

    def test_gradient(self):
        ns = fit_ns()
        L = ns['law'](self.N, self.D, *self.truth) + np.random.default_rng(
            1).normal(0, 0.01, len(self.N))
        data = np.log(self.N), np.log(self.D), np.log(L)
        p, h = np.array([0.4, 6.0, 6.2, 0.3, 0.25]), 1e-6
        f, g = ns['huber_objective'](p, *data)
        fd = [(ns['huber_objective'](p + h * e, *data)[0]
               - ns['huber_objective'](p - h * e, *data)[0]) / (2 * h)
              for e in np.eye(5)]
        np.testing.assert_allclose(g, fd, rtol=1e-4, atol=1e-10)


class FeasibilityTest(unittest.TestCase):
    def test_tiny_exponent_no_overflow(self):
        """foc reads 1/D = (b/B)^(1/β), which underflows to 0 near N_min
        where D overflows; a fit with β = 0.02 solves without warnings."""
        ns = math_ns()
        fit = tuple(np.float64(x) for x in (1.07, 54.7, 8.94, 0.22, 0.02))
        with np.errstate(over='raise', invalid='raise', divide='raise'):
            N, D = ns['solve_optimum'](np.float64(2.55), 1e11, *fit)
        self.assertTrue(np.isfinite(N) and np.isfinite(D))

    def test_reaches(self):
        code = page_cells()['budgets-ladder-optimum']
        ns = math_ns()
        exec(code[code.index('MAX_LOG ='):code.index('usable =')], ns)
        reaches = ns['reaches']
        self.assertTrue(reaches(3.27, *d2l.HOFFMANN_FIT))
        self.assertFalse(reaches(1.6, *d2l.HOFFMANN_FIT))  # E above it
        self.assertFalse(reaches(3.27, 1.69, 406.4, 410.7, 0.0, 0.28))
        self.assertFalse(reaches(3.27, 1.69, 406.4, 410.7, 0.05, 0.28))
        self.assertFalse(reaches(3.27, 1.69, 406.4, 0.5, 0.34, 0.28))  # D<1


class FormatTest(unittest.TestCase):
    def test_fmt_power(self):
        self.assertEqual(d2l.fmt_power(1e9), '10^9')
        self.assertEqual(d2l.fmt_power(7.2e11), '7×10^11')
        self.assertEqual(d2l.fmt_power(0), '0')
        self.assertEqual(d2l.fmt_power(2.34e12, 2, tex=True),
                         r'2.3\times10^{12}')
        self.assertEqual(d2l.fmt_power(1e11, tex=True), '10^{11}')

    def test_fmt_sig(self):
        self.assertEqual([d2l.fmt_sig(x) for x in (4367.6, 28.2, 0.374)],
                         ['4,368', '28', '0.37'])


def toy_packed():
    arch = d2l.Arch(L=2, d=32, H=4, H_kv=2, d_h=8, f=64, vocab=97, T=64,
                    rope_base=1e4, qk_norm=False, tie=True)
    torch.manual_seed(0)
    return d2l.PackedGPT.from_arch(arch).eval()


def toy_qwen():
    torch.manual_seed(0)
    return d2l.Qwen3GPT(97, 32, 4, 2, 2, head_dim=8, qk_norm=True,
                        ffn_hidden=64, max_len=64).eval()


class DecodeStepTest(unittest.TestCase):
    def check(self, model):
        ctx, steps, B, max_len = 9, 5, 3, 16
        X = torch.randint(0, 97, (B, ctx))
        ks, vs = model.init_cache(B, max_len)
        logits, ks, vs = model.forward_cached(X, ks, vs, 0)
        ks2, vs2 = ks.clone(), vs.clone()
        token = logits.argmax(-1, keepdim=True)
        tok2, pos = token.clone(), torch.tensor(ctx)
        step = d2l._decode_step(model, max_len)
        with torch.inference_mode():
            for t in range(ctx, ctx + steps):
                ref, ks, vs = model.forward_cached(token, ks, vs, t)
                got = step(tok2, ks2, vs2, pos)
                torch.testing.assert_close(got, ref, atol=1e-5, rtol=1e-5)
                token = ref.argmax(-1, keepdim=True)
                self.assertTrue(torch.equal(tok2, token))
            self.assertEqual(int(pos), ctx + steps)
        torch.testing.assert_close(ks2[:, :, :, :ctx + steps],
                                   ks[:, :, :, :ctx + steps])

    def test_packed(self):
        self.check(toy_packed())

    def test_qwen_qk_norm(self):
        self.check(toy_qwen())

    def test_per_layer_cache(self):
        """The compiled stack's cache: one separate tensor per layer, equal
        values, no shared storage; the step gives the same logits and
        writes on it as on the stacked cache (run step fix: the stacked
        layout made the compiled Qwen3 steps 3x slower than eager)."""
        model = toy_qwen()
        ctx, max_len = 9, 16
        args = d2l._decode_state(model, 2, ctx, max_len - ctx)
        token, ks, vs, pos = args
        token.random_(0, 97)
        _, ks2, vs2, _ = d2l._per_layer_cache(args)
        self.assertEqual(len(ks2), len(model.blks))
        ptrs = {t.untyped_storage().data_ptr() for t in [ks, *ks2, *vs2]}
        self.assertEqual(len(ptrs), 1 + 2 * len(model.blks))
        for i in range(len(ks2)):
            self.assertTrue(torch.equal(ks2[i], ks[i]))
            self.assertTrue(torch.equal(vs2[i], vs[i]))
        tok2, pos2 = token.clone(), pos.clone()
        step = d2l._decode_step(model, max_len)
        with torch.inference_mode():
            for _ in range(3):
                a = step(token, ks, vs, pos)
                b = step(tok2, ks2, vs2, pos2)
                torch.testing.assert_close(a, b, atol=0, rtol=0)
        self.assertTrue(torch.equal(torch.stack(ks2), ks))
        self.assertEqual(int(pos2), ctx + 3)

    def test_compiled_stack_gets_per_layer_cache(self):
        """_decode_stacks compiles the step on the per-layer cache and the
        eager step on the stacked one (CPU, GPU parts stubbed)."""
        seen = []

        def fake_compile(fn, mode=None):
            def run(token, ks, vs, pos):
                seen.append((type(ks), type(vs)))
                return fn(token, ks, vs, pos)
            return run
        with mock.patch.object(torch, 'compile', fake_compile), \
                mock.patch.object(d2l, '_profile_ops', return_value=7), \
                mock.patch.object(d2l, '_graph',
                                  lambda step, args: lambda: step(*args)), \
                mock.patch.object(d2l, '_time_steps',
                                  return_value=(1.0, 0.9, 1.1)):
            row = d2l._decode_stacks(toy_qwen(), 9, 4)
        self.assertTrue(seen)
        self.assertTrue(all(k is list and v is list for k, v in seen))
        self.assertEqual(row['compiled_ms'], 1.0)
        self.assertEqual((row['eager_ops'], row['compiled_ops']), (7, 7))

    def test_estimate(self):
        self.assertEqual(d2l._decode_estimate(10, 4, 2, 8, 5),
                         (20 + 64 + 60) / 2**30)


class ShapesAndPendingTest(unittest.TestCase):
    def test_r2_shapes(self):
        s = d2l.decode_shapes(['r2'])
        self.assertEqual(int(s['kv_bytes'][0]), 18_432)
        self.assertEqual(int(s['params'][0]), 138_440_448)

    def test_qwen_shapes(self):
        if not qwen_configs_cached():
            self.skipTest('Qwen3 configs not cached')
        with in_chapter():
            s = d2l.decode_shapes(['Qwen/Qwen3-0.6B'])
        self.assertEqual(int(s['kv_bytes'][0]), 2 * 28 * 8 * 128 * 2)
        self.assertEqual(int(s['params'][0]), 596_049_920)

    def test_pending_table(self):
        with in_chapter(), mock.patch.dict(os.environ, {'D2L_RERUN': ''}), \
                uncommitted(), mock.patch.object(
                    d2l, 'PRETRAIN_PENDING',
                    d2l.PRETRAIN_PENDING | {'decode-rates'}), \
                contextlib.redirect_stdout(io.StringIO()) as out:
            dec = d2l.decode_rates(['r2'], (1, 8), 1024, 128)
        self.assertEqual(out.getvalue().strip(), '[decode-rates pending]')
        self.assertEqual(dec.label, 'decode-rates pending')
        r = dec.rates
        self.assertEqual(list(r['batch']), [1, 8])
        self.assertTrue(r['tok_s'].isna().all())
        self.assertEqual(list(r.columns), d2l._DECODE_COLUMNS)
        self.assertEqual(list(dec.stacks.columns), d2l._STACK_COLUMNS)
        self.assertEqual(list(dec.stacks['model']), ['r2'])
        self.assertEqual(list(dec.box.columns), d2l._BOX_COLUMNS)
        self.assertEqual(len(dec.box), 1)
        self.assertTrue(dec.box.iloc[0].isna().all())
        r['roofline'] = [1.0, 2.0]
        with contextlib.redirect_stdout(io.StringIO()) as out:
            d2l.show_decode_table(r)
        self.assertEqual(len(out.getvalue().splitlines()), 3)

    def test_committed_table_checks_config(self):
        table = pd.DataFrame([dict(model='r2', params=1, kv_bytes=2, batch=1,
                                   tok_s=10.0, ms=100.0, ms_q1=99.0,
                                   ms_q3=101.0, peak_gib=1.0,
                                   stack='eager + CUDA graph', feasible=True,
                                   hf_ms=math.nan)])
        stacks = pd.DataFrame([dict(
            model='r2', eager_ops=700, compiled_ops=300, compiled_ms=0.8,
            compiled_q1=0.79, compiled_q3=0.81, dedicated_ms=math.nan,
            dedicated_q1=math.nan, dedicated_q3=math.nan,
            dedicated='not measured (vLLM exited 1)')])
        box = pd.DataFrame([dict(
            gpu='NVIDIA GeForce RTX 4090', copy_gib=2, copies=20,
            copy_gbs=918.0, copy_q1=917.0, copy_q3=919.0, tiny_kernels=1000,
            kernel_us=0.9, kernel_q1=0.89, kernel_q3=0.91)])
        with in_chapter(), mock.patch.object(d2l, '_rerun_dir',
                                             return_value=self.tmp):
            path = os.path.join(self.tmp, 'lm-decode-rates-v3.json.gz')
            d2l._write_result(path, 'json-table', dict(
                rates=table, stacks=stacks, box=box), dict(
                config=dict(models=['r2'], batches=[1], ctx=1024,
                            new_tokens=128), label=''))
            hub = {'lm-decode-rates-v3': ('x', 'y')}
            with mock.patch.dict(d2l.DATA_HUB, hub), mock.patch.object(
                    d2l, 'download_keyed', return_value=path):
                dec = d2l.decode_rates(['r2'], (1,), 1024, 128)
                self.assertIsInstance(dec, d2l.DecodeRates)
                self.assertEqual(dec.label, '')
                self.assertEqual(float(dec.rates['tok_s'][0]), 10.0)
                self.assertEqual(int(dec.stacks['eager_ops'][0]), 700)
                self.assertTrue(math.isnan(dec.stacks['dedicated_ms'][0]))
                self.assertEqual(float(dec.box['copy_gbs'][0]), 918.0)
                self.assertEqual(list(dec.stacks.columns), d2l._STACK_COLUMNS)
                with self.assertRaises(ValueError):
                    d2l.decode_rates(['r2'], (1,), 2048, 128)

    def setUp(self):
        import tempfile
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = self._tmp.name

    def tearDown(self):
        self._tmp.cleanup()


class HarnessCheckTest(unittest.TestCase):
    def test_slower_than_hf_stops(self):
        shapes = pd.DataFrame([dict(model='Qwen/Qwen3-0.6B', params=10,
                                    kv_bytes=4)])
        model = mock.Mock()
        model.token_emb.weight.shape = (97, 8)
        empty_box = pd.DataFrame([{}]).reindex(columns=d2l._BOX_COLUMNS)
        stack = dict(eager_ops=700, compiled_ops=300, compiled_ms=20.0,
                     compiled_q1=19.0, compiled_q3=21.0)
        dedicated = pd.DataFrame([dict(model='Qwen/Qwen3-0.6B',
                                       dedicated_ms=10.0, dedicated_q1=9.0,
                                       dedicated_q3=11.0,
                                       dedicated='vLLM 0.33.0')])
        with mock.patch.object(d2l, 'decode_shapes', return_value=shapes), \
                mock.patch.object(d2l, '_decode_box',
                                  return_value=empty_box), \
                mock.patch.object(d2l, '_decode_stacks', return_value=stack), \
                mock.patch.object(d2l, '_dedicated_rows',
                                  return_value=dedicated), \
                mock.patch.object(d2l, '_vllm_preflight',
                                  return_value='/v/python'), \
                mock.patch.object(d2l, '_decode_model', return_value=model), \
                mock.patch.object(d2l, '_time_decode',
                                  return_value=(30.0, 29.0, 31.0)), \
                mock.patch.object(d2l, '_hf_check_ms', return_value=25.0), \
                mock.patch.object(torch.cuda, 'reset_peak_memory_stats'), \
                mock.patch.object(torch.cuda, 'max_memory_reserved',
                                  return_value=2**30):
            with self.assertRaises(RuntimeError):
                d2l._decode_rates(['Qwen/Qwen3-0.6B'], (1,), 16, 4)
            d2l._hf_check_ms.return_value = 60.0
            res = d2l._decode_rates(['Qwen/Qwen3-0.6B'], (1,), 16, 4)
            self.assertEqual(d2l._dedicated_rows.call_args.kwargs['python'],
                             '/v/python')
        self.assertEqual(sorted(res), ['box', 'rates', 'stacks'])
        self.assertEqual(float(res['rates']['hf_ms'][0]), 60.0)
        self.assertEqual(list(res['stacks'].columns), d2l._STACK_COLUMNS)
        st = res['stacks'].iloc[0]
        self.assertEqual((st['eager_ops'], st['dedicated']),
                         (700, 'vLLM 0.33.0'))
        self.assertEqual(float(st['compiled_ms']), 20.0)

    def test_checks_before_measuring(self):
        """Models out of size order, or a missing vLLM environment, stop a
        regeneration before the card is touched."""
        shapes = pd.DataFrame(dict(model=['a', 'b'], params=[2, 1],
                                   kv_bytes=[1, 1]))
        with mock.patch.object(d2l, 'decode_shapes', return_value=shapes), \
                mock.patch.object(d2l, '_decode_box') as box:
            with self.assertRaises(ValueError):
                d2l._decode_rates(['a', 'b'], (1,), 16, 4)
            shapes['params'] = [1, 2]
            with mock.patch.object(d2l, '_vllm_preflight',
                                   side_effect=RuntimeError('no vLLM')), \
                    self.assertRaises(RuntimeError):
                d2l._decode_rates(['a', 'b'], (1,), 16, 4)
            box.assert_not_called()


# Events of one eager r2 decode step, recorded with torch.profiler
# (export_chrome_trace; S/fix/F50/probe, 2026-11-28; args trimmed): the
# metadata, span, CPU-op, launch, flow and overhead events around two
# kernels and a device copy. The full step held 768 kernels and 2 copies.
RECORDED_TRACE = [
    {'name': 'process_name', 'ph': 'M', 'pid': 63324, 'tid': 0,
     'args': {'name': 'python'}},
    {'ph': 'X', 'cat': 'Trace', 'pid': 'Spans', 'tid': 'PyTorch Profiler',
     'name': 'PyTorch Profiler (0)', 'dur': 26402.468},
    {'name': 'Iteration Start: PyTorch Profiler', 'ph': 'i', 's': 'g',
     'pid': 'Traces', 'tid': 'Trace PyTorch Profiler'},
    {'ph': 'X', 'cat': 'cpu_op', 'name': 'aten::to', 'pid': 63324,
     'tid': 63324, 'dur': 2638.844},
    {'ph': 'X', 'cat': 'overhead', 'name': 'Activity Buffer Request',
     'pid': -1, 'tid': 0, 'dur': 2244.359},
    {'ph': 'X', 'cat': 'cuda_runtime', 'name': 'cudaLaunchKernel',
     'pid': 63324, 'tid': 63324, 'dur': 43.221,
     'args': {'correlation': 10}},
    {'ph': 's', 'id': 10, 'pid': 63324, 'tid': 63324, 'cat': 'ac2g',
     'name': 'ac2g'},
    {'ph': 'X', 'cat': 'kernel', 'name': 'void at::native::unrolled_'
     'elementwise_kernel<at::native::direct_copy_kernel_cuda(...)>',
     'pid': 0, 'tid': 7, 'dur': 1.6, 'args': {'correlation': 10}},
    {'ph': 'f', 'id': 10, 'pid': 0, 'tid': 7, 'cat': 'ac2g',
     'name': 'ac2g', 'bp': 'e'},
    {'ph': 'X', 'cat': 'gpu_memcpy', 'name': 'Memcpy DtoD (Device -> '
     'Device)', 'pid': 0, 'tid': 7, 'dur': 0.928,
     'args': {'correlation': 79, 'bytes': 288}},
    {'ph': 'X', 'cat': 'cuda_driver', 'name': 'cuLaunchKernel',
     'pid': 63324, 'tid': 63324, 'dur': 8.31,
     'args': {'correlation': 437}},
    {'ph': 'X', 'cat': 'kernel', 'name': 'std::enable_if<!(false), void>'
     '::type internal::gemvx::kernel<...>', 'pid': 0, 'tid': 7,
     'dur': 3.2, 'args': {'correlation': 437}},
]


def fake_decode(params=(1e8, 6e8, 1.7e9, 4e9), ops=(800, 1200, 1500, 1900),
                dedicated=True):
    """A DecodeRates of fixed numbers for the page's four models."""
    models = d2l._decode_call()['models']
    rows = []
    for m, n in zip(models, params):
        for b in (1, 8, 32, 128):
            ms = 2 * n / 900e9 * 1e3 + 1.0 * b / 128
            rows.append(dict(model=m, params=n, kv_bytes=1000, batch=b,
                             tok_s=1e3 * b / ms, ms=ms, ms_q1=ms, ms_q3=ms,
                             peak_gib=1.0, stack='eager + CUDA graph',
                             feasible=True, hf_ms=math.nan))
    stacks = pd.DataFrame([dict(
        model=m, eager_ops=k, compiled_ops=k // 3, compiled_ms=1.0,
        compiled_q1=1.0, compiled_q3=1.0,
        dedicated_ms=0.5 if dedicated else math.nan,
        dedicated_q1=0.5 if dedicated else math.nan,
        dedicated_q3=0.5 if dedicated else math.nan,
        dedicated='vLLM 0.33.0' if dedicated else
        'not measured (no vLLM environment; set D2L_VLLM)')
        for m, k in zip(models, ops)])
    box = pd.DataFrame([dict(
        gpu='NVIDIA GeForce RTX 4090', copy_gib=2, copies=20, copy_gbs=900.0,
        copy_q1=899.0, copy_q3=901.0, tiny_kernels=1000, kernel_us=1.0,
        kernel_q1=0.99, kernel_q3=1.01)])
    return d2l.DecodeRates(pd.DataFrame(rows), stacks, box, '')


def anatomy_ns(dec):
    """The page's namespace after the decode cells, on dec (mocked)."""
    ns = math_ns()
    shapes = pd.DataFrame(dict(model=list(d2l._decode_call()['models']),
                               params=[1, 2, 3, 4],
                               kv_bytes=[18_432, 1, 1, 1]))
    with mock.patch.object(d2l, 'decode_shapes', return_value=shapes), \
            mock.patch.object(d2l, 'decode_rates', return_value=dec):
        out = run_cells(['budgets-decode-roofline', 'budgets-decode-rates'],
                        ns)
        cell = run_cells([ANATOMY], ns)
    d2l.plt.close('all')
    return ns, out, cell


ANATOMY = 'budgets-anatomy-of-a-batch-1-step'  # spec cell 8b


class DecodeAnatomyTest(unittest.TestCase):
    def test_copy_counts_read_and_write(self):
        # a 2 GiB copy in 4.68 ms moves 4 GiB: 918 GB/s, not 459
        gbs = d2l._copy_gbs(2 * 2**30, 4.68e-3)
        self.assertAlmostEqual(float(gbs), 2 * 2 * 2**30 / 4.68e-3 / 1e9)
        self.assertAlmostEqual(float(gbs), 917.7, places=1)
        np.testing.assert_allclose(d2l._copy_gbs(1e9, [1.0, 2.0]),
                                   [2.0, 1.0])

    def test_two_term_model(self):
        dec = fake_decode()
        ns, out, cell = anatomy_ns(dec)
        self.assertEqual(ns['BW_ACH'], 900e9)
        a = ns['anatomy']
        n, ops = 1e8, 800  # the first model, at 900 GB/s and 1 µs
        step_bytes = 2 * n + (1024 + 128) * 1000
        self.assertAlmostEqual(a['bytes_ms'].iloc[0], 1e3 * step_bytes / 900e9)
        self.assertAlmostEqual(a['fixed_ms'].iloc[0], ops * 1e-3)
        self.assertAlmostEqual(a['model_ms'].iloc[0],
                               1e3 * step_bytes / 900e9 + 0.8)
        self.assertAlmostEqual(a['weights_mb'].iloc[0], 200.0)
        self.assertEqual(list(a['compiled']), [1.0] * 4)
        # the roofline of the decode table is drawn at the copy bandwidth
        r = ns['rates']
        first = r[(r['batch'] == 1)].iloc[0]
        self.assertAlmostEqual(first['roofline'], 900e9 / step_bytes)
        lines = cell.splitlines()
        self.assertEqual(len(lines), 12)
        for line in lines:
            self.assertLessEqual(len(line), 80, line)
        self.assertEqual(lines[0], 'copy bandwidth (read + write): '
                                   '900 GB/s, IQR 899–901 (89% of datasheet)')
        self.assertEqual(lines[1], 'fixed cost per kernel in a CUDA graph: '
                                   '1.00 µs, IQR 0.99–1.01')
        self.assertIn('kernels dedicated  ms; dedicated: vLLM 0.33.0',
                      lines[7])
        self.assertEqual(lines[8].split(), ['r2', f'{a["eager"].iloc[0]:.2f}',
                                            '1.00', '266', '0.50'])
        self.assertEqual(list(a['compiled_kernels']), [266, 400, 500, 633])
        self.assertNotIn('—', cell)

    def test_rows_must_be_by_size(self):
        """decode_rates refuses models out of size order (the anatomy
        cell reads its rows by size), on every path."""
        dec = fake_decode(params=(6e8, 1e8, 1.7e9, 4e9))
        parts = dict(rates=dec.rates, stacks=dec.stacks, box=dec.box)
        with mock.patch.object(d2l, '_pretrain_result', return_value=parts):
            with self.assertRaises(ValueError):
                d2l.decode_rates(d2l._decode_call()['models'],
                                 (1, 8, 32, 128), 1024, 128)
        dec = fake_decode()
        parts = dict(rates=dec.rates, stacks=dec.stacks, box=dec.box)
        with mock.patch.object(d2l, '_pretrain_result', return_value=parts):
            ok = d2l.decode_rates(d2l._decode_call()['models'],
                                  (1, 8, 32, 128), 1024, 128)
        self.assertEqual(list(ok.stacks.columns), d2l._STACK_COLUMNS)

    def test_copy_bandwidth(self):
        box = fake_decode().box.iloc[0]
        self.assertEqual(d2l.copy_bandwidth(box, 1008e9), 900e9)
        pending = pd.DataFrame([{}]).reindex(columns=d2l._BOX_COLUMNS)
        self.assertEqual(d2l.copy_bandwidth(pending.iloc[0], 1008e9), 1008e9)
        a = pd.DataFrame(dict(weights_mb=[1.0], kernels=[1], bytes_ms=[1.0],
                              fixed_ms=[1.0], model_ms=[2.0], eager=[2.0],
                              compiled=[1.0], compiled_kernels=[1],
                              dedicated=[1.0], stack=['vLLM 0.33.0']),
                         index=['r2'])
        with contextlib.redirect_stdout(io.StringIO()) as out:
            d2l.show_decode_anatomy(a, pending.iloc[0], 1008e9)
        self.assertEqual(out.getvalue().splitlines()[0],
                         'copy bandwidth (read + write): — (pending: '
                         'datasheet 1,008 GB/s used below)')

    def test_dedicated_not_measured_display(self):
        _, _, cell = anatomy_ns(fake_decode(dedicated=False))
        lines = cell.splitlines()
        self.assertTrue(lines[7].endswith('dedicated: not measured'))
        self.assertEqual(lines[8].split()[-1], '—')
        for line in lines:
            self.assertLessEqual(len(line), 80, line)

    def test_kernel_census(self):
        self.assertEqual(d2l._kernel_census(RECORDED_TRACE),
                         {'kernel': 2, 'gpu_memcpy': 1, 'gpu_memset': 0})
        self.assertEqual(d2l._kernel_census([]),
                         {'kernel': 0, 'gpu_memcpy': 0, 'gpu_memset': 0})

    def test_no_vllm_environment(self):
        env = {k: v for k, v in os.environ.items() if k != 'D2L_VLLM'}
        with mock.patch.dict(os.environ, env, clear=True), \
                mock.patch('shutil.which', return_value=None):
            self.assertIsNone(d2l._vllm_python())
            rows = d2l._dedicated_rows(['r2', 'Qwen/Qwen3-0.6B'], 1024, 128)
        self.assertEqual(list(rows.columns), d2l._DEDICATED_COLUMNS)
        self.assertEqual(list(rows['model']), ['r2', 'Qwen/Qwen3-0.6B'])
        self.assertTrue(rows['dedicated_ms'].isna().all())
        self.assertTrue(rows['dedicated'].str.startswith(
            'not measured (no vLLM environment').all())
        with mock.patch.dict(os.environ, {'D2L_VLLM': 'none'}):
            self.assertIsNone(d2l._vllm_python())
            rows = d2l._dedicated_rows(['r2'], 1024, 128)
        self.assertEqual(rows['dedicated'][0], 'not measured (D2L_VLLM=none)')

    def test_vllm_preflight(self):
        """A regeneration needs the pinned vLLM, checked before it
        measures; D2L_VLLM=none records the rows as not measured."""
        import subprocess
        with mock.patch.dict(os.environ, {'D2L_VLLM': 'none'}):
            self.assertIsNone(d2l._vllm_preflight())
        env = {k: v for k, v in os.environ.items() if k != 'D2L_VLLM'}
        with mock.patch.dict(os.environ, env, clear=True), \
                mock.patch.object(d2l, '_vllm_python', return_value=None), \
                self.assertRaisesRegex(RuntimeError, 'set D2L_VLLM'):
            d2l._vllm_preflight()
        for out, ok in (('0.32.1\n', False), ('note\n0.33.0\n', True)):
            done = subprocess.CompletedProcess([], 0, out, '')
            with mock.patch.dict(os.environ, env, clear=True), \
                    mock.patch.object(d2l, '_vllm_python',
                                      return_value='/v/python'), \
                    mock.patch('subprocess.run', return_value=done):
                if ok:
                    self.assertEqual(d2l._vllm_preflight(), '/v/python')
                else:
                    with self.assertRaisesRegex(RuntimeError, 'pinned'):
                        d2l._vllm_preflight()

    def test_vllm_python_next_to_executable(self):
        import tempfile
        with tempfile.TemporaryDirectory() as tmp:
            exe = os.path.join(tmp, 'vllm')
            self.assertIsNone(d2l._vllm_python(exe))  # no python beside it
            open(os.path.join(tmp, 'python'), 'w').close()
            self.assertEqual(d2l._vllm_python(exe),
                             os.path.join(tmp, 'python'))
            with mock.patch.dict(os.environ, {'D2L_VLLM': exe}):
                self.assertEqual(d2l._vllm_python(),
                                 os.path.join(tmp, 'python'))

    def test_dedicated_subprocess_protocol(self):
        """The spec each engine gets, the row of a run that succeeds, and
        the row of one that fails (subprocess mocked)."""
        import json
        import subprocess
        import tempfile
        specs, envs = [], []

        def run(cmd, env, timeout):
            with open(cmd[2]) as f:
                specs.append(json.load(f))
            envs.append(env)
            if specs[-1]['model'].endswith('1.7B'):
                return subprocess.CompletedProcess(cmd, 1, 'boom', '')
            with open(cmd[3], 'w') as f:
                json.dump(dict(ms=4.0, q1=3.9, q3=4.1, vllm='0.33.0',
                               mode='cudagraph FULL_AND_PIECEWISE, async '
                               'scheduling on'), f)
            return subprocess.CompletedProcess(  # vLLM logs to stdout
                cmd, 0, 'INFO Capturing CUDA graphs (decode, FULL)\n', '')

        meta = mock.Mock()
        meta.token_emb.weight.shape = (151_936, 8)
        with tempfile.TemporaryDirectory() as tmp, \
                mock.patch.object(d2l, '_rerun_dir', return_value=tmp), \
                mock.patch.object(d2l, '_vllm_python',
                                  return_value='/x/python'), \
                mock.patch.object(d2l, '_decode_config',
                                  return_value=(1, 1, 1, meta)), \
                mock.patch.object(torch.cuda, 'mem_get_info',
                                  return_value=(20 * 2**30, 24 * 2**30)), \
                mock.patch.object(d2l, '_run_group', side_effect=run), \
                contextlib.redirect_stderr(io.StringIO()) as err:
            rows = d2l._dedicated_rows(['Qwen/Qwen3-0.6B',
                                        'Qwen/Qwen3-1.7B'], 1024, 128)
            self.assertEqual(os.listdir(tmp), [])  # the folder is gone
        self.assertEqual(specs[0]['revision'],
                         d2l.HF_REVISIONS['Qwen/Qwen3-0.6B'])
        self.assertEqual((specs[0]['ctx'], specs[0]['new_tokens'],
                          specs[0]['vocab']), (1024, 128, 151_936))
        self.assertLessEqual(specs[0]['memory'], 0.85)
        self.assertEqual(envs[0]['HF_HUB_OFFLINE'], '1')
        self.assertNotIn('PYTHONPATH', envs[0])
        self.assertEqual(float(rows['dedicated_ms'][0]), 4.0)
        self.assertEqual(rows['dedicated'][0], 'vLLM 0.33.0')
        self.assertTrue(math.isnan(rows['dedicated_ms'][1]))
        self.assertEqual(rows['dedicated'][1], 'not measured (vLLM exited 1)')
        self.assertIn('boom', err.getvalue())
        self.assertEqual(envs[0]['VLLM_ALLOW_INSECURE_SERIALIZATION'], '1')
        self.assertEqual(rows['dedicated_mode'][0],
                         'cudagraph FULL_AND_PIECEWISE, async scheduling on')
        self.assertIn('Capturing CUDA graphs (decode, FULL)', err.getvalue())
        self.assertIn('vLLM (Qwen/Qwen3-0.6B): cudagraph FULL_AND_PIECEWISE',
                      err.getvalue())

    def test_dedicated_failures_cost_one_row(self):
        """A timeout, or an exception (here a missing result file), gives
        that model a 'not measured' row; the other models are measured."""
        import json
        import subprocess
        import tempfile

        def run(cmd, env, timeout):
            with open(cmd[2]) as f:
                model = json.load(f)['model']
            if model.endswith('0.6B'):
                raise subprocess.TimeoutExpired(cmd, timeout)
            if model.endswith('4B'):
                with open(cmd[3], 'w') as f:
                    json.dump(dict(ms=9.0, q1=8.9, q3=9.1, vllm='0.33.0',
                                   mode='m'), f)
            return subprocess.CompletedProcess(cmd, 0, '', '')

        meta = mock.Mock()
        meta.token_emb.weight.shape = (151_936, 8)
        models = ['Qwen/Qwen3-0.6B', 'Qwen/Qwen3-1.7B', 'Qwen/Qwen3-4B']
        with tempfile.TemporaryDirectory() as tmp, \
                mock.patch.object(d2l, '_rerun_dir', return_value=tmp), \
                mock.patch.object(d2l, '_decode_config',
                                  return_value=(1, 1, 1, meta)), \
                mock.patch.object(torch.cuda, 'mem_get_info',
                                  return_value=(20 * 2**30, 24 * 2**30)), \
                mock.patch.object(d2l, '_run_group', side_effect=run), \
                contextlib.redirect_stderr(io.StringIO()) as err:
            rows = d2l._dedicated_rows(models, 1024, 128, python='/x/py')
            self.assertEqual(os.listdir(tmp), [])
        self.assertEqual(list(rows['dedicated']), [
            'not measured (vLLM timed out)',
            'not measured (FileNotFoundError)', 'vLLM 0.33.0'])
        self.assertEqual(float(rows['dedicated_ms'][2]), 9.0)
        self.assertIn('timed out after 1800 s', err.getvalue())
        self.assertIn('Traceback', err.getvalue())

    def test_run_group_kills_the_group(self):
        """A driver's child (as vLLM's engine core) does not survive the
        driver: neither a timeout nor a normal exit (real processes)."""
        import subprocess
        import sys
        import tempfile

        def gone(pid):
            for _ in range(100):
                try:
                    with open(f'/proc/{pid}/stat') as f:
                        if f.read().split(') ')[-1][0] in 'ZX':
                            return True
                except (FileNotFoundError, ProcessLookupError):
                    return True
                time.sleep(0.05)
            return False

        with tempfile.TemporaryDirectory() as tmp:
            for wait, timeout in ((60, 1.0), (0, 30)):
                pidfile = os.path.join(tmp, f'child-{wait}')
                code = ('import subprocess, sys, time; '
                        'c = subprocess.Popen([sys.executable, "-c", '
                        '"import time; time.sleep(60)"], '
                        'stdout=subprocess.DEVNULL, '
                        'stderr=subprocess.DEVNULL); '
                        f'open({pidfile!r}, "w").write(str(c.pid)); '
                        f'time.sleep({wait})')
                cmd = [sys.executable, '-c', code]
                if wait:
                    with self.assertRaises(subprocess.TimeoutExpired):
                        d2l._run_group(cmd, dict(os.environ), timeout)
                else:
                    r = d2l._run_group(cmd, dict(os.environ), timeout)
                    self.assertEqual(r.returncode, 0)
                with open(pidfile) as f:
                    self.assertTrue(gone(int(f.read())), wait)

    def test_vllm_driver_runs(self):
        """The driver against a stub vllm package (CPU): the timing
        protocol's result and the engine mode it asks the worker for."""
        import json
        import subprocess
        import sys
        import tempfile
        stub = textwrap.dedent('''\
            import types
            __version__ = '0.33.0'
            calls = []


            class SamplingParams:
                def __init__(self, max_tokens, **kw):
                    self.max_tokens = max_tokens


            class LLM:
                def __init__(self, **kw):
                    calls.append(kw)

                def generate(self, prompts, params, use_tqdm):
                    out = types.SimpleNamespace(
                        token_ids=[0] * params.max_tokens)
                    return [types.SimpleNamespace(outputs=[out])]

                def collective_rpc(self, fn):
                    w = types.SimpleNamespace(
                        model_runner=types.SimpleNamespace(
                            compilation_config=types.SimpleNamespace(
                                cudagraph_mode=types.SimpleNamespace(
                                    name='FULL_AND_PIECEWISE'))),
                        vllm_config=types.SimpleNamespace(
                            scheduler_config=types.SimpleNamespace(
                                async_scheduling=True)))
                    return [fn(w)]
            ''')
        with tempfile.TemporaryDirectory() as tmp:
            os.makedirs(os.path.join(tmp, 'vllm'))
            with open(os.path.join(tmp, 'vllm', '__init__.py'), 'w') as f:
                f.write(stub)
            with open(os.path.join(tmp, 'vllm', 'inputs.py'), 'w') as f:
                f.write('def TokensPrompt(prompt_token_ids):\n'
                        '    return prompt_token_ids\n')
            paths = [os.path.join(tmp, x) for x in
                     ('driver.py', 'spec.json', 'out.json')]
            with open(paths[0], 'w') as f:
                f.write(d2l._vllm_decode_script())
            with open(paths[1], 'w') as f:
                json.dump(dict(model='m', revision=None, ctx=8, new_tokens=4,
                               repeats=3, memory=0.5, vocab=100), f)
            r = subprocess.run([sys.executable, *paths], capture_output=True,
                               text=True, env=dict(os.environ, PYTHONPATH=tmp),
                               timeout=120)
            self.assertEqual(r.returncode, 0, r.stderr)
            with open(paths[2]) as f:
                out = json.load(f)
        self.assertEqual(out['vllm'], '0.33.0')
        self.assertEqual(out['mode'],
                         'cudagraph FULL_AND_PIECEWISE, async scheduling on')
        self.assertTrue(math.isfinite(out['ms']))
        self.assertLessEqual(out['q1'], out['ms'])
        self.assertLessEqual(out['ms'], out['q3'])

    def test_vllm_driver_compiles(self):
        src = d2l._vllm_decode_script()
        compile(src, 'vllm_decode.py', 'exec')
        self.assertTrue(src.startswith('import json\n'))
        self.assertIn('skip_tokenizer_init=True', src)
        self.assertIn('enable_prefix_caching=False', src)
        self.assertIn('llm.collective_rpc(engine_mode)', src)

    def test_no_replaced_key_read(self):
        """F50 (run step: v3): the page reads lm-decode-rates-v3; v1 occurs
        only in its registration (gone once v3 is registered: then
        nowhere); v2 (compiled stack on the stacked cache) nowhere."""
        old = 'lm-decode-rates-v1'
        self.assertEqual(d2l.PRETRAIN_ARTIFACTS['decode-rates'][0],
                         'lm-decode-rates-v3')
        with open(d2l.__file__) as f:
            self.assertNotIn('lm-decode-rates-v2', f.read())
        self.assertNotIn(old, ''.join(page_cells().values()))
        with open(d2l.__file__) as f:
            lib = f.read()
        self.assertIn(lib.count(old), (0, 2))
        if old in d2l.DATA_HUB:
            self.assertIn(f"d2l.DATA_HUB['{old}'] = (\n    "
                          f"d2l.LM_DATA_URL + '{old}.json.gz',", lib)


class LadderTest(unittest.TestCase):
    def test_plan(self):
        plan = d2l._ladder_plan()
        fin = plan[plan['finished']]
        self.assertEqual(len(fin), 12)
        self.assertEqual(len(plan) - len(fin), 8)
        r2 = sorted(fin[fin['size'] == 'r2']['tokens'])
        self.assertEqual(r2, [786_432_000, 1_572_864_000, 3_145_728_000])
        n = dict(zip(fin['size'], fin['N']))
        self.assertEqual(n, {'ladder-25m': 25_172_352,
                             'ladder-54m': 54_275_904,
                             'ladder-88m': 88_096_512, 'r2': 138_440_448})

    def test_simulated(self):
        with mock.patch.object(d2l, 'PRETRAIN_PENDING',
                               d2l.PRETRAIN_PENDING | C1), uncommitted(), \
                contextlib.redirect_stdout(io.StringIO()) as out:
            a, b = d2l.ladder_points(), d2l.ladder_points()
        self.assertIn('simulated at the Hoffmann fit', out.getvalue())
        with contextlib.redirect_stdout(io.StringIO()) as out:
            self.assertTrue(d2l.show_ladder_label(a))
        self.assertEqual(out.getvalue().strip(),
                         f'[{d2l.SIMULATED_LADDER}]')
        self.assertEqual(len(a), 12)
        self.assertTrue(a['finished'].all())
        pd.testing.assert_frame_equal(a, b)
        self.assertEqual(list(a.columns), d2l._LADDER_COLUMNS)
        self.assertEqual(list(dict.fromkeys(a['size'])),
                         list(d2l.LADDER_SIZES))

    def test_absent_raises(self):
        pending = d2l.PRETRAIN_PENDING - C1
        with mock.patch.object(d2l, 'PRETRAIN_PENDING', pending), \
                uncommitted(), mock.patch.dict(os.environ, {'D2L_RERUN': ''}):
            with self.assertRaises(KeyError):
                d2l.ladder_points()

    def test_committed(self):
        rows = [dict(size=s, P=n, run=s, step=1, tokens=t, tokens_per_param=0,
                     finished=f, val_loss=3.0 + i, bpb=1.0)
                for i, (s, n, t, f) in enumerate(
                    d2l._ladder_plan().itertuples(index=False))]
        Evals = d2l.LadderEvals
        fake = Evals(pd.DataFrame(rows), pd.DataFrame(), 'smoke')
        hub = {d2l.PRETRAIN_ARTIFACTS['ladder-evals'][0]: ('x', 'y')}
        with mock.patch.dict(d2l.DATA_HUB, hub), mock.patch.object(
                d2l, 'load_artifact', return_value=fake), \
                contextlib.redirect_stdout(io.StringIO()):
            pts = d2l.ladder_points()
        self.assertEqual(len(pts), 20)
        self.assertTrue(pts['finished'][:12].all())
        self.assertFalse(pts['finished'][12:].any())
        np.testing.assert_allclose(pts['tokens_per_param'],
                                   pts['tokens'] / pts['N'])
        with contextlib.redirect_stdout(io.StringIO()) as out:
            self.assertFalse(d2l.show_ladder_label(pts))
        self.assertEqual(out.getvalue().strip(), '[smoke]')
        finished = Evals(pd.DataFrame([r for r in rows if r['finished']]),
                         pd.DataFrame(), '')
        with mock.patch.dict(d2l.DATA_HUB, hub), mock.patch.object(
                d2l, 'load_artifact', return_value=finished), \
                contextlib.redirect_stdout(io.StringIO()):
            with self.assertRaises(ValueError):  # no plateau points
                d2l.ladder_points()


class TrainingRateTest(unittest.TestCase):
    def test_from_log(self):
        arch = d2l.r2_config('r2').arch
        log = pd.DataFrame(dict(tok_s=[1e6, 2e6, 2e6], world=[4, 4, 4],
                                mfu=[0.3, 0.35, 0.35]))
        log.attrs['config'] = dict(runs=[dict(arch=arch._asdict())])
        r = d2l.training_rate(log)
        self.assertAlmostEqual(r.seconds, 4 / 2e6)
        self.assertEqual(r.N, d2l.flops_per_token(arch) / 6)
        self.assertAlmostEqual(r.mfu, 0.35)

    def test_pending(self):
        with contextlib.redirect_stdout(io.StringIO()) as out:
            r = d2l.training_rate(pd.DataFrame())
        self.assertIn('MFU 0.40 assumed', out.getvalue())
        peak = d2l.GPU_PEAK_BF16['NVIDIA GeForce RTX 4090']
        self.assertAlmostEqual(r.seconds, 6 * r.N / (0.4 * peak))


class JobsTest(unittest.TestCase):
    def test_call(self):
        cells = page_cells()
        code = cells['budgets-decode-roofline']
        m = re.search(r'^MODELS = (\(.*?\))$', code, re.S | re.M)
        call = d2l._decode_call()
        self.assertEqual(eval(m.group(1)), call['models'])
        self.assertIn('CTX = 1024', code)
        self.assertEqual(call['ctx'], 1024)
        self.assertIn('NEW_TOKENS = 128', cells['budgets-decode-rates'])
        self.assertIn("d2l.decode_rates(MODELS, batches=(1, 8, 32, 128), "
                      "ctx=CTX,\n                       "
                      "new_tokens=NEW_TOKENS)", cells['budgets-decode-rates'])
        self.assertEqual(call['batches'], (1, 8, 32, 128))
        self.assertEqual(call['new_tokens'], 128)
        self.assertEqual(d2l.PRETRAIN_JOBS['decode-rates'][0], 'decode_rates')
        self.assertEqual(d2l.PRETRAIN_JOBS['decode-rates'][1](), call)
        self.assertIn('decode-rates', d2l.PRETRAIN_RERUN_NAMES)


class PageTest(unittest.TestCase):
    """The whole page on the pending path (C1 and the decode rates
    pending), on the CPU: every cell runs, every output is at most 15
    lines of at most 100 columns, and cells 12-17 take under 90 s."""
    def test_pending_page(self):
        if not qwen_configs_cached():
            self.skipTest('Qwen3 configs not cached')
        ns, fit_cells, t_fit, outs = {}, False, 0.0, {}
        with in_chapter(), mock.patch.object(  # decode rates pending too
                d2l, 'PRETRAIN_PENDING',
                d2l.PRETRAIN_PENDING | C1 | {'decode-rates'}), \
                uncommitted(), mock.patch.dict(os.environ, {'D2L_RERUN': ''}):
            for name, code in page_cells().items():
                fit_cells |= name == FIT_FIRST
                t = time.time()
                with contextlib.redirect_stdout(io.StringIO()) as out:
                    exec(code, ns)
                t_fit += (time.time() - t) if fit_cells else 0.0
                outs[name] = out.getvalue()
                lines = out.getvalue().splitlines()
                self.assertLessEqual(len(lines), 15, name)
                for line in lines:
                    self.assertLessEqual(len(line), 100, (name, line))
                d2l.plt.close('all')
        self.assertLess(t_fit, 90)
        self.assertEqual(ns['dof'], 7)
        label = f'[{d2l.SIMULATED_LADDER}]'
        for name in FIT_CELLS[2:]:  # every fit cell's output carries it
            self.assertTrue(outs[name].startswith(label), name)
        self.assertIn('no verdict', outs['budgets-intervals'])
        self.assertNotIn('inside the 95% interval', outs['budgets-intervals'])
        self.assertIn('simulated ladder: no plateau points to add',
                      outs['budgets-plateau'])
        self.assertIn('roofline × 1 (rates pending)',
                      outs['budgets-measured-optimum'])
        anatomy = outs[ANATOMY].splitlines()  # spec cell 8b: 12 lines
        self.assertEqual(len(anatomy), 12)
        self.assertTrue(all(len(line) <= 80 for line in anatomy))
        self.assertEqual(ns['BW_ACH'], ns['BW'])  # the datasheet's pending
        self.assertTrue(anatomy[0].startswith(
            'copy bandwidth (read + write): — (pending'))

    def test_ill_identified_ladder_time(self):
        """A ladder like the smoke run's (exponents poorly pinned, so the
        refits run long): fit, recovery and bootstrap at the spec's fallback
        of 500 resamples take under 90 s."""
        plan = d2l._ladder_plan()
        fin = plan[plan['finished']].reset_index(drop=True)
        N, D = fin['N'].to_numpy(float), fin['tokens'].to_numpy(float)
        smoke_fit = (1.07, 54.7, 8.94, 0.22, 0.12)  # the smoke ladder's fit
        E, A, B, alpha, beta = smoke_fit
        fin['val_loss'] = (E + A / N ** alpha + B / D ** beta
                           + np.random.default_rng(0).normal(0, 0.06, len(N)))
        ns = math_ns()
        ns['fin'] = d2l._with_label(fin, 'smoke')
        cells = page_cells()
        t = time.time()
        with contextlib.redirect_stdout(io.StringIO()) as out:
            for name in FIT_CELLS[:5]:
                code = cells[name].replace('RESAMPLES = 1000',
                                           'RESAMPLES = 500')
                exec(code, ns)
        t = time.time() - t
        self.assertIn('500 resamples', out.getvalue())
        self.assertIn('cannot pin', out.getvalue())
        self.assertLess(t, 90)


if __name__ == '__main__':
    unittest.main()
