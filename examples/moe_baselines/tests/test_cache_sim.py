"""CPU tests: offline expert-cache simulator (examples/moe_baselines/bench/cache_sim.py).

Needs numpy (+ numba optional; both paths are checked when numba is importable), no torch/megatron:
  PYTHONPATH=examples/moe_baselines/bench python -m pytest examples/moe_baselines/tests/test_cache_sim.py -q
(login node: a venv with numpy/numba/pytest, or the container via research/runs/tools/ctest.sh).
"""
import itertools
import json
import os
import sys
from collections import OrderedDict

import numpy as np
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', 'bench'))
import cache_sim as cs  # noqa: E402

NONE = cs.NONE
EXPECTED = os.path.join(HERE, '..', 'expected_params.json')


# ---------------------------------------------------------------------------------------------
# synthetic traces
# ---------------------------------------------------------------------------------------------
def local_trace(rng, L, T, k, E, p_keep=0.7):
    """[L, T, k] with exactly k distinct experts per row and some token-to-token locality."""
    sel = np.zeros((L, T, k), np.uint8)
    for l in range(L):
        cur = list(rng.choice(E, k, replace=False))
        for t in range(T):
            nxt = [e for e in cur if rng.random() < p_keep]
            while len(nxt) < k:
                e = int(rng.integers(E))
                if e not in nxt:
                    nxt.append(e)
            cur = nxt
            sel[l, t] = sorted(cur)
    return sel


def chunk_trace(rng, L, T, k, E, C):
    sel = np.zeros((L, T, k), np.uint8)
    for l in range(L):
        for c0 in range(0, T, C):
            sel[l, c0:c0 + C] = np.sort(rng.choice(E, k, replace=False))
    return sel


def window_reset(T):
    r = np.zeros(T, np.bool_)
    r[0] = True
    return r


def bufs(L, n=4):
    return [np.zeros(L, np.int64) for _ in range(n)]


# ---------------------------------------------------------------------------------------------
# pure-Python references
# ---------------------------------------------------------------------------------------------
def ref_lru_per_t(sel_l, reset, slots):
    """One layer: loads at each t, OrderedDict LRU (request order = slot order)."""
    T = sel_l.shape[0]
    d = OrderedDict()
    out = np.zeros(T, np.int64)
    for t in range(T):
        if reset[t]:
            d.clear()
        req = [int(e) for e in sel_l[t] if e != NONE]
        for e in req:
            if e in d:
                d.move_to_end(e)
            else:
                out[t] += 1
                d[e] = True
        while len(d) > slots:
            victim = next(iter(d))
            assert victim not in req
            d.popitem(last=False)
    return out


def ref_global_lru(sel, reset, capacity):
    L, T, _ = sel.shape
    d = OrderedDict()
    loads = 0
    for t in range(T):
        if reset[t]:
            d.clear()
        for l in range(L):
            req = [(l, int(e)) for e in sel[l, t] if e != NONE]
            for key in req:
                if key in d:
                    d.move_to_end(key)
                else:
                    loads += 1
                    d[key] = True
            while len(d) > capacity:
                d.popitem(last=False)
    return loads


def brute_opt(sel_l, slots):
    """Minimum loads over all eviction choices (tiny instances): exhaustive search."""
    T = sel_l.shape[0]
    best = [10 ** 9]

    def rec(t, res, loads):
        if loads >= best[0]:
            return
        if t == T:
            best[0] = loads
            return
        req = {int(e) for e in sel_l[t] if e != NONE}
        new = res | req
        loads += len(req - res)
        if len(new) <= slots:
            rec(t + 1, frozenset(new), loads)
            return
        cand = sorted(new - req)
        for drop in itertools.combinations(cand, len(new) - slots):
            rec(t + 1, frozenset(new - set(drop)), loads)

    rec(0, frozenset(), 0)
    return best[0]


# Verbatim copy of cache_sim._les_layers before the FK/OM variant option (bench-eval c0c8dc700), kept
# as the FK regression reference (compiled with the same njit as the simulator).
def _les_layers_prev(sel, pred, reset, c, K, num_experts, steady_from,
                crit, pf_loads, pf_useful, pf_wasted, evicts, steady):
    """LES (Lookahead Expert Scheduling) per layer: window of c + K slots, one LRU shared by cache and
    prefetch. At token t, layer l: (1) prefetch the top-K prediction for (t, l) that is not resident
    (inserted as MRU; eviction protects the prediction); (2) demand R: misses are critical-path loads;
    eviction pass 0 skips R and the prediction, pass 1 only R. A prefetched expert evicted (or still
    unused at the end/reset) before any demand hit is wasted. Returns the peak resident experts."""
    L, T, k = sel.shape
    cap = c + K
    peak_sizes = np.zeros(T, np.int64)
    for l in range(L):
        stamp = np.full(num_experts, -1, np.int64)
        pend = np.zeros(num_experts, np.bool_)
        prot = np.full(num_experts, -1, np.int64)  # token at which the expert is predicted
        size = 0
        clock = 0
        for t in range(T):
            if reset[t]:
                for e in range(num_experts):
                    if stamp[e] >= 0 and pend[e]:
                        pf_wasted[l] += 1
                    stamp[e] = -1
                    pend[e] = False
                size = 0
            # (1) prefetch
            first = clock
            for j in range(K):
                e = pred[l, t, j]
                if e == NONE:
                    continue
                prot[e] = t
                if stamp[e] < 0:
                    stamp[e] = clock
                    clock += 1
                    pend[e] = True
                    pf_loads[l] += 1
                    if t >= steady_from:
                        steady[l] += 1
                    size += 1
            while size > cap:
                best = -1
                bstamp = 1 << 62
                for e in range(num_experts):
                    s = stamp[e]
                    if s >= 0 and prot[e] != t and s < bstamp:
                        bstamp = s
                        best = e
                if best < 0:  # cannot happen while cap >= K
                    for e in range(num_experts):
                        s = stamp[e]
                        if s >= 0 and s < first and s < bstamp:
                            bstamp = s
                            best = e
                if pend[best]:
                    pf_wasted[l] += 1
                    pend[best] = False
                stamp[best] = -1
                size -= 1
                evicts[l] += 1
            # (2) demand
            first = clock
            for j in range(k):
                e = sel[l, t, j]
                if e == NONE:
                    continue
                if stamp[e] < 0:
                    crit[l] += 1
                    if t >= steady_from:
                        steady[l] += 1
                    size += 1
                elif pend[e]:
                    pf_useful[l] += 1
                pend[e] = False
                stamp[e] = clock
                clock += 1
            while size > cap:
                best = -1
                bstamp = 1 << 62
                for e in range(num_experts):
                    s = stamp[e]
                    if s >= 0 and s < first and prot[e] != t and s < bstamp:
                        bstamp = s
                        best = e
                if best < 0:
                    for e in range(num_experts):
                        s = stamp[e]
                        if s >= 0 and s < first and s < bstamp:
                            bstamp = s
                            best = e
                if pend[best]:
                    pf_wasted[l] += 1
                    pend[best] = False
                stamp[best] = -1
                size -= 1
                evicts[l] += 1
            peak_sizes[t] += size
        for e in range(num_experts):
            if stamp[e] >= 0 and pend[e]:
                pf_wasted[l] += 1
    peak = 0
    for t in range(T):
        if peak_sizes[t] > peak:
            peak = peak_sizes[t]
    return peak



_les_layers_prev = cs.njit(_les_layers_prev)


def _py_les(pf_protect):
    core = cs._les_core.py_func if cs.HAVE_NUMBA else cs._les_core

    def les(sel, pred, reset, c, K, E, steady_from, *b):
        return core(sel, pred, reset, c, K, E, steady_from, pf_protect, *b)
    return les


def _compiled_les(pf_protect):
    def les(sel, pred, reset, c, K, E, steady_from, *b):
        return cs._les_core(sel, pred, reset, c, K, E, steady_from, pf_protect, *b)
    return les


def kernels():
    """(name, lru, global, belady, les) for the compiled and the plain-Python kernels."""
    ks = [('compiled' if cs.HAVE_NUMBA else 'python',
           cs._lru_layers, cs._lru_global, cs._belady_layers, cs._les_layers)]
    if cs.HAVE_NUMBA:
        ks.append(('python', cs._lru_layers.py_func, cs._lru_global.py_func,
                   cs._belady_layers.py_func, _py_les(1)))
    return ks


def les_kernels():
    """(name, variant, les kernel with the FK signature) for both variants and both kernel paths."""
    ks = []
    for v, pfp in (('fk', 1), ('om', 0)):
        ks.append((f"{'compiled' if cs.HAVE_NUMBA else 'python'}-{v}", v, _compiled_les(pfp)))
        if cs.HAVE_NUMBA:
            ks.append((f'python-{v}', v, _py_les(pfp)))
    return ks


LES_KERNELS = les_kernels()
LES_IDS = [x[0] for x in LES_KERNELS]


KERNELS = kernels()
IDS = [k[0] for k in KERNELS]


# ---------------------------------------------------------------------------------------------
# tests
# ---------------------------------------------------------------------------------------------
@pytest.mark.parametrize('kern', KERNELS, ids=IDS)
def test_lru_matches_reference(kern):
    _, lru, glob, _, _ = kern
    rng = np.random.default_rng(0)
    L, T, k, E = 3, 300, 4, 16
    sel = local_trace(rng, L, T, k, E, p_keep=0.5)
    sel[1, 40:60] = NONE  # shared-only rows
    sel[2, 100, 2:] = NONE  # partial rows are allowed by the kernels
    reset = window_reset(T)
    reset[150] = True
    for slots in (4, 5, 8, 12):
        b = bufs(L)
        lru(sel, reset, slots, E, 0, *b)
        for l in range(L):
            assert b[0][l] == ref_lru_per_t(sel[l], reset, slots).sum()
        g = bufs(L)
        glob(sel, reset, slots * L, E, 0, *g)
        assert g[0].sum() == ref_global_lru(sel, reset, slots * L)


@pytest.mark.parametrize('kern', KERNELS, ids=IDS)
def test_c_equals_k_gives_nfe(kern):
    """slots = k, exactly k experts per row: replacements == NFE * pairs, cold fills == k per layer
    per reset segment, loads == k + NFE contributions."""
    _, lru, _, _, _ = kern
    rng = np.random.default_rng(1)
    L, T, k, E = 4, 500, 4, 64
    sel = local_trace(rng, L, T, k, E)
    for reset in (window_reset(T), np.isin(np.arange(T), [0, 77, 300])):
        loads, ev, st, cold = bufs(L)
        lru(sel, reset, k, E, 0, loads, ev, st, cold)
        nfe, pairs = cs.nfe_window(sel, reset, E)
        assert pairs == T - reset.sum()
        np.testing.assert_array_equal(ev, nfe)
        np.testing.assert_array_equal(cold, k * reset.sum())
        np.testing.assert_array_equal(loads, nfe + k * reset.sum())


@pytest.mark.parametrize('kern', KERNELS, ids=IDS)
def test_chunk_constant_loads_only_at_boundaries(kern):
    _, lru, _, belady, _ = kern
    rng = np.random.default_rng(2)
    L, T, k, E, C = 3, 512, 4, 64, 16
    sel = chunk_trace(rng, L, T, k, E, C)
    reset = window_reset(T)
    for slots in (4, 8, 16):
        for l in range(L):
            per_t = ref_lru_per_t(sel[l], reset, slots)
            assert per_t[np.arange(T) % C != 0].sum() == 0
            assert per_t.sum() <= k * (T // C)
        b = bufs(L)
        lru(sel, reset, slots, E, 0, *b)
        assert b[0].sum() == sum(ref_lru_per_t(sel[l], reset, slots).sum() for l in range(L))
        # bound used in the plan: <= L * k / C per token at slots = k
        if slots == k:
            assert b[0].sum() / T <= L * k / C + 1e-12
        bb = bufs(L)
        belady(sel, reset, slots, E, 0, *bb)
        assert bb[0].sum() <= b[0].sum()


@pytest.mark.parametrize('kern', KERNELS, ids=IDS)
def test_belady_le_lru_and_optimal(kern):
    _, lru, _, belady, _ = kern
    rng = np.random.default_rng(3)
    L, T, k, E = 4, 400, 4, 24
    sel = local_trace(rng, L, T, k, E, p_keep=0.4)
    reset = window_reset(T)
    reset[200] = True
    for slots in (4, 6, 8, 16):
        a, bl = bufs(L), bufs(L)
        lru(sel, reset, slots, E, 0, *a)
        belady(sel, reset, slots, E, 0, *bl)
        assert (bl[0] <= a[0]).all(), (slots, bl[0], a[0])
        np.testing.assert_array_equal(bl[3], bl[0] - bl[1])
    # Belady equals the exhaustive optimum on tiny instances (set requests, k = 2)
    for seed in range(12):
        r = np.random.default_rng(100 + seed)
        tiny = np.sort(np.stack([r.choice(5, 2, replace=False) for _ in range(9)]), 1)[None].astype(np.uint8)
        for slots in (2, 3, 4):
            b = bufs(1)
            belady(tiny, window_reset(9), slots, 5, 0, *b)
            assert b[0][0] == brute_opt(tiny[0], slots), (seed, slots)


@pytest.mark.parametrize('kern', KERNELS, ids=IDS)
def test_cyclic_sweep_lru_never_hits(kern):
    """Lory-style cyclic sweep over N > slots experts: LRU hits 0; Belady with spare slots hits."""
    _, lru, glob, belady, _ = kern
    N, rounds, k = 16, 8, 1
    sel = np.tile(np.arange(N, dtype=np.uint8), rounds).reshape(1, -1, k)
    T = sel.shape[1]
    reset = window_reset(T)
    for slots in (1, 4, 8, 15):
        b = bufs(1)
        lru(sel, reset, slots, N, 0, *b)
        assert b[0][0] == T  # every request misses
        g = bufs(1)
        glob(sel, reset, slots, N, 0, *g)
        assert g[0][0] == T
        bl = bufs(1)
        belady(sel, reset, slots, N, 0, *bl)
        if slots >= 2:  # one slot cannot hit a sweep of distinct experts under any policy
            assert bl[0][0] < T
    la = cs.lory_accounting(412_433_664)
    assert la['B']['loads_per_token_lru'] == pytest.approx(5.75)
    assert la['A']['resident_params'] == 4_753_538_304  # expected_params.json "lory" total


@pytest.mark.parametrize('kern', KERNELS, ids=IDS)
def test_les_k0_is_lru_and_perfect_predictor(kern):
    _, lru, _, _, les = kern
    rng = np.random.default_rng(4)
    L, T, k, E = 3, 400, 4, 32
    sel = local_trace(rng, L, T, k, E, p_keep=0.5)
    reset = window_reset(T)
    names = 6
    for slots in (4, 8, 16):
        a = bufs(L)
        lru(sel, reset, slots, E, 0, *a)
        empty = np.full((L, T, 0), NONE, np.uint8)
        b = bufs(L, names)
        les(sel, empty, reset, slots, 0, E, 0, *b)
        crit, pf, useful, wasted, ev, st = b
        np.testing.assert_array_equal(crit, a[0])
        assert pf.sum() == useful.sum() == wasted.sum() == 0
        np.testing.assert_array_equal(ev, a[1])
    # perfect predictor (prediction = the real set, K = k): no critical miss, nothing wasted
    for c in (0, 4, 8):
        b = bufs(L, names)
        les(sel, sel.copy(), reset, c, k, E, 0, *b)
        crit, pf, useful, wasted, ev, st = b
        assert crit.sum() == 0
        assert wasted.sum() == 0
        np.testing.assert_array_equal(pf, useful)
        # total loads with c = 0 equal LRU at slots = k (the prefetch only moves loads off the path)
        if c == 0:
            a = bufs(L)
            lru(sel, reset, k, E, 0, *a)
            np.testing.assert_array_equal(pf, a[0])
    # a useless predictor: every prefetch wasted, critical misses == LRU at the same window c+K
    bad = np.full((L, T, 2), NONE, np.uint8)
    for l in range(L):
        for t in range(T):
            free = [e for e in range(E) if e not in sel[l, max(t - 50, 0):t + 50].ravel()]
            bad[l, t] = free[:2] if len(free) >= 2 else NONE
    b = bufs(L, names)
    les(sel, bad, reset, 6, 2, E, 0, *b)
    crit, pf, useful, wasted, ev, st = b
    assert useful.sum() == 0 and wasted.sum() == pf.sum() > 0


@pytest.mark.parametrize('kern', LES_KERNELS, ids=LES_IDS)
def test_les_k0_is_lru_both_variants(kern):
    _, _, les = kern
    rng = np.random.default_rng(14)
    L, T, k, E = 3, 300, 4, 32
    sel = local_trace(rng, L, T, k, E, p_keep=0.5)
    reset = window_reset(T)
    reset[150] = True
    for slots in (4, 6, 12):
        a = bufs(L)
        cs._lru_layers(sel, reset, slots, E, 0, *a)
        b = bufs(L, 6)
        les(sel, np.full((L, T, 0), NONE, np.uint8), reset, slots, 0, E, 0, *b)
        np.testing.assert_array_equal(b[0], a[0])
        np.testing.assert_array_equal(b[4], a[1])
        assert b[1].sum() == b[2].sum() == b[3].sum() == 0


def test_les_fk_vs_om_eviction_hand_trace():
    """k = 1, c = 1, K = 2 (window 3), experts A..E = 0..4:
      t0 pred [A, B] -> prefetch A, B;            demand A: hit
      t1 pred [C, D] -> prefetch C, D, overflow:  both variants evict B (oldest, not predicted/claimed)
                                                  demand C: hit
      t2 pred [A, E] -> A resident, prefetch E, overflow:
           FK evicts D (oldest outside the prediction {A, E}) -> demand A hits
           OM evicts A (oldest slot not claimed by this batch, no prediction protection) -> A is a
           critical miss; the demand eviction then removes D (pass 0 keeps the predicted E)."""
    A, B, C, D, E_ = 0, 1, 2, 3, 4
    sel = np.array([[[A], [C], [A]]], np.uint8)
    pred = np.array([[[A, B], [C, D], [A, E_]]], np.uint8)
    reset = window_reset(3)
    want = dict(fk=dict(crit=0, pf=5, useful=2, wasted=3, ev=2), om=dict(crit=1, pf=5, useful=2, wasted=3, ev=3))
    for _, v, les in LES_KERNELS:
        b = bufs(1, 6)
        peak = les(sel, pred, reset, 1, 2, 8, 0, *b)
        crit, pf, useful, wasted, ev, st = (int(x[0]) for x in b)
        assert dict(crit=crit, pf=pf, useful=useful, wasted=wasted, ev=ev) == want[v], v
        assert peak == 3
    # the original kernel (FK) gives the same counts
    b = bufs(1, 6)
    _les_layers_prev(sel, pred, reset, 1, 2, 8, 0, *b)
    assert [int(x[0]) for x in b[:5]] == [0, 5, 2, 3, 2]


def test_les_fk_regression_vs_previous_kernel():
    """FK numbers equal the kernel before the variant option, kernel level and through simulate()."""
    rng = np.random.default_rng(21)
    L, T, k, E = 4, 1500, 4, 64
    sel = local_trace(rng, L, T, k, E, p_keep=0.6)
    reset = window_reset(T)
    reset[700] = True
    # a noisy predictor: half the real next set plus random experts, width 8
    pred = np.full((L, T, 8), NONE, np.uint8)
    for l in range(L):
        for t in range(T):
            keep = [int(e) for e in sel[l, t] if rng.random() < 0.6]
            while len(keep) < 8:
                e = int(rng.integers(E))
                if e not in keep:
                    keep.append(e)
            pred[l, t] = keep
    for c, K in ((4, 4), (12, 4), (2, 2), (8, 8)):
        a, b = bufs(L, 6), bufs(L, 6)
        pa = _les_layers_prev(sel, np.ascontiguousarray(pred[:, :, :K]), reset, c, K, E, 100, *a)
        pb = cs._les_layers(sel, np.ascontiguousarray(pred[:, :, :K]), reset, c, K, E, 100, *b)
        assert pa == pb
        for x, y in zip(a, b):
            np.testing.assert_array_equal(x, y)
        r = cs.run_les(sel[None], pred[None], reset[None], c, K, E, 100, 'fk', False)
        for n, x in zip(('crit', 'pf_loads', 'pf_useful', 'pf_wasted', 'evicts', 'steady'), a):
            np.testing.assert_array_equal(r[n][0], x)


def test_les_perfect_predictor_both_variants():
    """Prediction = the real set (K = k): FK never misses; OM can (a resident predicted expert is not
    protected from the prefetch eviction) but never more than LRU at the same window."""
    rng = np.random.default_rng(8)
    L, T, k, E = 3, 600, 4, 32
    sel = local_trace(rng, L, T, k, E, p_keep=0.5)
    reset = window_reset(T)
    for c in (4, 8):
        fk, om, lru = bufs(L, 6), bufs(L, 6), bufs(L)
        cs._les_core(sel, sel.copy(), reset, c, k, E, 0, 1, *fk)
        cs._les_core(sel, sel.copy(), reset, c, k, E, 0, 0, *om)
        cs._lru_layers(sel, reset, c + k, E, 0, *lru)
        assert fk[0].sum() == 0 and fk[3].sum() == 0
        assert om[0].sum() <= lru[0].sum()
    # first-layer mask: only layer 0 loses its prediction (FK: its misses equal LRU at the window)
    tr_pred = cs.les_pred(sel[None], k, no_first=True)[0]
    assert (tr_pred[0] == NONE).all() and (tr_pred[1:] == sel[1:]).all()
    b, lru = bufs(L, 6), bufs(L)
    cs._les_core(sel, tr_pred, reset, 4, k, E, 0, 1, *b)
    cs._lru_layers(sel, reset, 4 + k, E, 0, *lru)
    assert b[0][0] == lru[0][0] and b[0][1:].sum() == 0


def test_les_window_off_and_no_cache():
    rng = np.random.default_rng(9)
    L, T, k, E = 3, 400, 4, 32
    sel = local_trace(rng, L, T, k, E, p_keep=0.6)
    sel[1, 10:20, 3] = NONE  # rows with fewer experts
    reset = window_reset(T)
    reset[200] = True
    kern = [cs._les_off_layers] + ([cs._les_off_layers.py_func] if cs.HAVE_NUMBA else [])
    for f in kern:
        # K = 0: no cache, every requested expert read
        b = bufs(L)
        f(sel, np.full((L, T, 0), NONE, np.uint8), reset, 0, E, 1, *b)
        np.testing.assert_array_equal(b[0], (sel != NONE).sum(axis=(1, 2)))
        assert b[1].sum() == 0
        # perfect predictor without the stale filter: no critical miss, nothing wasted
        b = bufs(L)
        f(sel, sel.copy(), reset, k, E, 0, *b)
        assert b[0].sum() == 0 and b[3].sum() == 0
        np.testing.assert_array_equal(b[1], b[2])
        # with the source's stale filter, experts the layer used at the previous token are not
        # prefetched (its map still lists them) and are read on demand: |R_t & R_{t-1}| per step
        b = bufs(L)
        f(sel, sel.copy(), reset, k, E, 1, *b)
        want = np.zeros(L, np.int64)
        for l in range(L):
            for t in range(T):
                if reset[t]:
                    continue
                cur = {int(e) for e in sel[l, t] if e != NONE}
                prv = {int(e) for e in sel[l, t - 1] if e != NONE}
                want[l] += len(cur & prv)
        np.testing.assert_array_equal(b[0], want)
        np.testing.assert_array_equal(b[0] + b[2], (sel != NONE).sum(axis=(1, 2)))
    # duplicate ids in a prediction are read once
    s1 = np.array([[[1, 2]]], np.uint8)
    p1 = np.array([[[1, 1, 3, NONE]]], np.uint8)
    b = bufs(1)
    cs._les_off_layers(s1, p1, window_reset(1), 4, 8, 1, *b)
    assert [int(x[0]) for x in b] == [1, 2, 1, 1]


def test_peak_resident_and_budget_grid():
    with open(EXPECTED) as f:
        exp = json.load(f)
    u = cs.UNIT_768
    assert u == 2_949_120
    tok = cs.model_params(dict(num_moe_layers=23, num_experts=64, unit_params=u), exp, 'token')
    stp = cs.model_params(dict(num_moe_layers=18, num_experts=64, unit_params=u), exp, 'stepped')
    o618 = cs.model_params(dict(num_moe_layers=18, num_experts=64, unit_params=u), exp, 'ours_6x18')
    assert tok['nonrouted'] == cs.REF_NONROUTED == 413_846_784
    assert stp['nonrouted'] == o618['nonrouted'] == 472_419_584
    # C = k = 4 per layer: resident = active for both layouts
    assert tok['nonrouted'] + 23 * 4 * u == exp['token']['active'] == 685_165_824
    assert stp['nonrouted'] + 18 * 4 * u == exp['stepped']['active'] == 684_756_224
    assert cs.gb(exp['token']['active']) == pytest.approx(1.370, abs=1e-3)
    # matched total bytes: 6:18 slots for the 1:23 grid 8 / 16 / 32
    for c_ref, want in ((4, 4), (8, 9), (16, 19), (32, 39)):
        M = cs.REF_NONROUTED + 23 * c_ref * u
        assert cs.matched_slots(M, tok['nonrouted'], 23, u) == c_ref
        assert cs.matched_slots(M, stp['nonrouted'], 18, u) == want
    with pytest.raises(ValueError):
        cs.model_params(dict(num_moe_layers=23, num_experts=64, unit_params=u, total_params=1), exp, 'token')
    # measured peak of a per-layer LRU = sum over layers of min(slots, distinct experts seen)
    rng = np.random.default_rng(5)
    L, T, k, E = 5, 300, 4, 64
    sel = local_trace(rng, L, T, k, E, p_keep=0.3)
    sel[4] = np.tile(np.array([1, 2, 3, 4], np.uint8), (T, 1))  # a layer that never changes
    for slots in (4, 8, 32):
        b = bufs(L)
        peak = cs._lru_layers(sel, window_reset(T), slots, E, 0, *b)
        distinct = [len(np.unique(sel[l])) for l in range(L)]
        assert peak == sum(min(slots, d) for d in distinct)


def _synthetic_npz_trace(W=3, L=4, T=1024, k=4, E=64, nonrouted=413_846_784, with_pred=True):
    rng = np.random.default_rng(6)
    sel = np.stack([local_trace(rng, L, T, k, E) for _ in range(W)])
    tokens = rng.integers(0, 1000, (W, T)).astype(np.int32)
    tokens[:, 0] = cs.BOS
    tokens[1, 300] = cs.BOS
    u = cs.UNIT_768
    meta = dict(num_moe_layers=L, num_experts=E, topk=k, unit_params=u,
                total_params=nonrouted + L * E * u, routed_params=L * E * u)
    tr = dict(sel=sel, tokens=tokens, top1_g=sel[..., 0].copy(), meta=meta)
    if with_pred:
        pred = np.full((W, L, T, 8), NONE, np.uint8)
        pred[..., :4] = sel  # perfect prefix
        tr['pred'] = pred
    return tr


def test_simulate_end_to_end(tmp_path):
    tr = _synthetic_npz_trace()
    res = cs.simulate(tr, grid=(4, 8, 12), les_k=(4, 8), steady_from=256)
    L, k = 4, 4
    pts = {(p['rule'], p['c_ref']): p for p in res['grid']}
    p4 = pts[('per_layer', 4)]
    # C = k: LRU replacements per token == NFE per token * pairs / tokens
    W, T = 3, 1024
    pairs = W * (T - 1)
    assert p4['lru']['replacements']['per_token'] * W * T == pytest.approx(res['nfe']['per_token'] * pairs)
    assert p4['lru']['peak_resident_params'] == 413_846_784 + L * k * cs.UNIT_768
    assert p4['belady']['loads']['per_token'] <= p4['lru']['loads']['per_token'] + 1e-12
    # M1: only runtime configs (c >= k); c = 0 (0+4, 0+8) is the window-off mode, reported once
    for p in res['grid']:
        for name, d in p.get('les', {}).items():
            assert d['c'] >= k and d['window'] == d['c'] + d['K']
            assert d['clamped'] == (p['slots'] - d['K'] < k)
            assert d['K'] <= k or d['variant'] == 'om'  # FK truncates the prediction to top-k
    assert p4['les'] == {}
    p8 = pts[('per_layer', 8)]
    assert set(p8['les']) == {'fk_K4', 'fk_nofirst_K4', 'om_K4', 'om_evict_K4'}
    assert p8['les']['fk_K4']['c'] == 4 and p8['les']['fk_K4']['critical_misses']['per_token'] == 0.0
    assert p8['les']['om_K4']['first_layer_pred'] is False and p8['les']['om_evict_K4']['first_layer_pred']
    p12 = pts[('per_layer', 12)]
    assert p12['les']['om_K8']['c'] == 4 and 'fk_K8' not in p12['les']
    off = res['les_window_off']
    assert off['no_cache']['loads']['per_token'] == pytest.approx(L * k)
    assert set(off) == {'no_cache', 'om_off_K4', 'om_off_nofilter_K4', 'om_off_K8', 'om_off_nofilter_K8'}
    assert all('shared_bank = on' in off[n]['assumes'] for n in off if n != 'no_cache')
    # perfect prefix of width 4, no stale filter: only the first MoE layer (never predicted in OM) misses
    assert off['om_off_nofilter_K4']['critical_misses']['per_token'] == pytest.approx(k)
    assert off['om_off_nofilter_K4']['critical_misses']['per_layer'][1:] == [0.0] * (L - 1)
    # 1 <= c < k is clamped up to k (window then exceeds the budget): slots 6, K 4 -> c 4, window 8
    rows = dict((n, d) for n, d in cs._les_grid_point(
        tr['sel'], tr['pred'], np.stack([cs.reset_mask(None, T, 'window')] * W), 6, k, 64, 256, (4,), ('fk',),
        False, np.full(W, T), np.full(W, T - 256), cs.model_params(tr['meta'])).items())
    assert rows['fk_K4']['c'] == 4 and rows['fk_K4']['clamped'] and rows['fk_K4']['window'] == 8
    fk_only = cs.simulate(tr, grid=(8,), les_k=(4, 8), steady_from=256, les_variants=('fk',), les_no_first=False)
    assert set(fk_only['grid'][0]['les']) == {'fk_K4'} and set(fk_only['les_window_off']) == {'no_cache'}
    lo, hi = p8['lru']['loads']['ci95']
    assert lo <= p8['lru']['loads']['per_token'] <= hi
    assert set(res['sticky_metrics']) == {'sel_slot0', 'g_argmax'}
    # npz round trip + CLI
    path = tmp_path / 'tr.npz'
    np.savez(path, sel=tr['sel'], tokens=tr['tokens'], top1_g=tr['top1_g'], pred=tr['pred'],
             meta=np.array(json.dumps(tr['meta'])))
    out = cs.main([str(path), '--grid', '4', '--les-k', '4', '--reset', 'bos', '--steady-from', '128'])
    assert out['reset'] == 'bos' and os.path.exists(str(path).replace('.npz', '.sim_bos.json'))
    # the BOS reset adds one cold fill segment in window 1: more loads than the window reset
    win = cs.simulate(tr, grid=(4,), les_k=(), steady_from=128)
    assert out['grid'][0]['lru']['loads']['per_token'] > win['grid'][0]['lru']['loads']['per_token']


def test_simulate_without_pred_has_no_les_blocks():
    tr = _synthetic_npz_trace(W=2, T=400, with_pred=False)
    res = cs.simulate(tr, grid=(8,), les_k=(4,), steady_from=64, policies=('lru',))
    assert 'les_semantics' not in res and 'les' not in res['grid'][0]
    assert set(res['les_window_off']) == {'no_cache'}
    assert res['les_window_off']['no_cache']['loads']['per_token'] == pytest.approx(4 * 4)


def test_dense_trace():
    res = cs.simulate(dict(meta=dict(num_moe_layers=0, total_params=683_281_664)))
    assert res['dense']['loads_per_token'] == 0.0
    assert res['dense']['resident_params'] == 683_281_664
