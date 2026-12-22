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


def kernels():
    """(name, lru, global, belady, les) for the compiled and the plain-Python kernels."""
    ks = [('compiled' if cs.HAVE_NUMBA else 'python',
           cs._lru_layers, cs._lru_global, cs._belady_layers, cs._les_layers)]
    if cs.HAVE_NUMBA:
        ks.append(('python', cs._lru_layers.py_func, cs._lru_global.py_func,
                   cs._belady_layers.py_func, cs._les_layers.py_func))
    return ks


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
    res = cs.simulate(tr, grid=(4, 8), les_k=(4, 8), steady_from=256)
    L, k = 4, 4
    pts = {(p['rule'], p['c_ref']): p for p in res['grid']}
    p4 = pts[('per_layer', 4)]
    # C = k: LRU replacements per token == NFE per token * pairs / tokens
    W, T = 3, 1024
    pairs = W * (T - 1)
    assert p4['lru']['replacements']['per_token'] * W * T == pytest.approx(res['nfe']['per_token'] * pairs)
    assert p4['lru']['peak_resident_params'] == 413_846_784 + L * k * cs.UNIT_768
    assert p4['belady']['loads']['per_token'] <= p4['lru']['loads']['per_token'] + 1e-12
    assert 'K8' not in p4['les'] and p4['les']['K4']['c'] == 0
    assert p4['les']['K4']['critical_misses']['per_token'] == 0.0
    p8 = pts[('per_layer', 8)]
    assert p8['les']['K8']['c'] == 0 and p8['les']['K4']['c'] == 4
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


def test_dense_trace():
    res = cs.simulate(dict(meta=dict(num_moe_layers=0, total_params=683_281_664)))
    assert res['dense']['loads_per_token'] == 0.0
    assert res['dense']['resident_params'] == 683_281_664
