"""CPU tests: modeled decode-latency simulator (examples/moe_baselines/bench/les_latency.py).

  PYTHONPATH=examples/moe_baselines/bench python -m pytest examples/moe_baselines/tests/test_les_latency.py -q
"""
import json
import os
import sys

import numpy as np
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', 'bench'))
import cache_sim as cs  # noqa: E402
import les_latency as ll  # noqa: E402

NONE = cs.NONE


def local_trace(rng, L, T, k, E, p_keep=0.6):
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


def noisy_pred(rng, sel, width, E, p=0.6):
    L, T, _ = sel.shape
    pred = np.full((L, T, width), NONE, np.uint8)
    for l in range(L):
        for t in range(T):
            keep = [int(e) for e in sel[l, t] if e != NONE and rng.random() < p]
            while len(keep) < width:
                e = int(rng.integers(E))
                if e not in keep:
                    keep.append(e)
            pred[l, t] = keep
    return pred


def trace(W=2, L=4, T=500, k=4, E=32, seed=0):
    rng = np.random.default_rng(seed)
    sel = np.stack([local_trace(rng, L, T, k, E) for _ in range(W)])
    pred = np.stack([noisy_pred(rng, sel[w], 8, E) for w in range(W)])
    meta = dict(num_moe_layers=L, num_experts=E, topk=k, unit_params=cs.UNIT_768)
    return dict(sel=sel, pred=pred, meta=meta)


def kernels():
    return [ll._lat_window] + ([ll._lat_window.py_func] if cs.HAVE_NUMBA else [])


def run(kern, tr, spec, s_read=0.0, tau=0.0, t_attn=0.0, t_moe=0.0, t_sync=0.0, t_dense=0.0, t_head=0.0,
        windows=None):
    sel, pred = tr['sel'], tr['pred']
    W, L, T = sel.shape[:3]
    acc = np.zeros(ll.NACC)
    for w in range(windows or W):
        K = spec['K']
        p = cs.les_pred(pred[w], K, spec['no_first']) if K else np.full((L, T, 0), NONE, np.uint8)
        kern(np.ascontiguousarray(sel[w]), p, cs.reset_mask(None, T, 'window'), spec['mode'], spec['c'], K,
             tr['meta']['num_experts'], spec['pf_protect'], spec['stale'], s_read, tau, t_attn, t_moe, t_sync,
             t_dense, t_head, acc)
    return acc


def specs(k=4):
    return ll.method_specs(k, (8, 16), les_k=(4,), om_k=(4, 8), off_k=(4, 8), pred_width=8)


@pytest.mark.parametrize('kern', kernels(), ids=lambda f: 'python' if hasattr(f, '__code__') else 'compiled')
def test_infinite_bandwidth_matches_ideal_counts_and_is_compute_bound(kern):
    """BW -> infinity: no arm is dropped, every prefetch lands, so the demand / prefetch reads equal
    cache_sim's ideal-overlap counts exactly, and the time is pure compute."""
    tr = trace()
    sel, pred = tr['sel'], tr['pred']
    W, L, T, k = sel.shape
    E = tr['meta']['num_experts']
    resets = np.stack([cs.reset_mask(None, T, 'window')] * W)
    ta, tm, ts, td, th = 0.2, 0.3, 0.05, 0.4, 0.1
    for sp in specs(k):
        acc = run(kern, tr, sp, 0.0, 0.0, ta, tm, ts, td, th)
        assert acc[ll.A_DROP] == 0 and acc[ll.A_DUP] == 0 and acc[ll.A_LATE] == 0 and acc[ll.A_STALL] == 0
        assert acc[ll.A_TIME] == pytest.approx(W * T * (td + th + L * (ta + ts + tm)))
        if sp['mode'] == ll.MODE_WINDOW:
            if sp['K'] == 0:
                r = cs.run_policy('lru', sel, resets, sp['c'], E, 0)
                crit, pf, useful, wasted = r['loads'].sum(), 0, 0, 0
            else:
                r = cs.run_les(sel, pred, resets, sp['c'], sp['K'], E, 0,
                               'fk' if sp['pf_protect'] else 'om', sp['no_first'])
                crit, pf, useful, wasted = (r[n].sum() for n in ('crit', 'pf_loads', 'pf_useful', 'pf_wasted'))
        else:
            r = cs.run_les_off(sel, pred, resets, sp['K'], E, bool(sp['stale']))
            crit, pf, useful, wasted = (r[n].sum() for n in ('crit', 'pf_loads', 'pf_useful', 'pf_wasted'))
        assert (acc[ll.A_DEMAND], acc[ll.A_PF], acc[ll.A_USEFUL], acc[ll.A_WASTED]) == (crit, pf, useful, wasted), \
            sp['method']


def test_zero_compute_is_bytes_over_bandwidth():
    tr = trace(seed=1)
    s = 0.7  # ms per expert read
    for sp in specs():
        acc = run(ll._lat_window, tr, sp, s_read=s)
        assert acc[ll.A_COMPUTE] == 0
        if sp['K'] == 0:  # LRU / no-cache: time = loads * S_e / BW exactly
            assert acc[ll.A_TIME] == pytest.approx(acc[ll.A_DEMAND] * s)
        else:  # LES: between the critical bytes and all bytes read
            assert acc[ll.A_DEMAND] * s - 1e-6 <= acc[ll.A_TIME] <= (acc[ll.A_DEMAND] + acc[ll.A_PF]) * s + 1e-6
    # one device: every read is served before the window ends except at most the last prefetch job
    # (<= K experts; the worker takes a new job only when idle), so time >= (all reads - W * K) * S_e / BW.
    # At exactly zero compute this is the demand bound above (the one armed job per window is pushed back
    # behind every demand batch and never served), so check it with a little compute, where most arms
    # are served
    W = tr['sel'].shape[0]
    for sp in specs():
        if sp['K'] == 0:
            continue
        acc = run(ll._lat_window, tr, sp, s_read=s, t_attn=0.05, t_moe=0.05)
        assert acc[ll.A_ARMS] > 100 * W, sp['method']
        tail = W * sp['K'] * s
        assert acc[ll.A_TIME] >= (acc[ll.A_DEMAND] + acc[ll.A_PF]) * s - tail - 1e-6, sp['method']
    # no compute to hide behind: prefetch is mostly dropped (worker busy) or arrives late
    om = [sp for sp in specs() if sp['method'] == 'om_C16_K8'][0]
    acc = run(ll._lat_window, tr, om, s_read=s)
    assert acc[ll.A_DROP] > 0


def test_time_monotone_in_bandwidth_and_lru_formula():
    tr = trace(seed=2)
    lru = [sp for sp in specs() if sp['method'] == 'lru_C8'][0]
    fk = [sp for sp in specs() if sp['method'] == 'fk_C8_K4'][0]
    comp = dict(t_attn=0.1, t_moe=0.2, t_sync=0.05, t_dense=0.3, t_head=0.3)
    W, L, T = tr['sel'].shape[:3]
    c_time = W * T * (0.6 + L * 0.35)
    prev = None
    for s in (2.0, 1.0, 0.3, 0.05, 0.0):
        a = run(ll._lat_window, tr, lru, s_read=s, tau=0.01, **comp)
        nsteps = a[ll.A_STALL]  # stall = loads * s + tau per layer-step with a miss
        assert a[ll.A_TIME] == pytest.approx(c_time + nsteps)
        assert a[ll.A_STALL] >= a[ll.A_DEMAND] * s
        b = run(ll._lat_window, tr, fk, s_read=s, **comp)  # monotone on this trace (not a general law)
        if prev is not None:
            assert b[ll.A_TIME] <= prev + 1e-6
        prev = b[ll.A_TIME]


def test_window_off_late_job_is_not_used():
    """Window off: a prefetch batch still running when its layer starts is not used at all (take()),
    and the next arm while the worker is busy is dropped."""
    L, T, k, E = 2, 1, 1, 8
    sel = np.array([[[1]], [[2]]], np.uint8)
    pred = np.array([[[NONE, NONE]], [[2, 3]]], np.uint8)
    spec = dict(mode=ll.MODE_OFF, c=0, K=2, pf_protect=0, stale=1, no_first=True)
    tr = dict(sel=sel[None], pred=pred[None], meta=dict(num_experts=E))
    # read 1 ms per expert; layer 1 starts 0.5 ms after the arm -> late, expert 2 read on demand
    acc = run(ll._lat_window, tr, spec, s_read=1.0, t_attn=0.5)
    assert acc[ll.A_LATE] == 1 and acc[ll.A_USEFUL] == 0 and acc[ll.A_WASTED] == 2
    assert acc[ll.A_DEMAND] == 2 and acc[ll.A_PF] == 2
    # t = 0: layer 0 demand 1 ms (0.5 + 1 = 1.5), arm at 1.5 (job until 3.5), layer 1 at 2.0 waits for
    # the in-service prefetch expert (until 2.5), then its own read (3.5); pushed-back prefetch ends 4.5
    assert acc[ll.A_TIME] == pytest.approx(3.5)
    # enough compute: the batch lands, expert 2 is a free hit
    acc = run(ll._lat_window, tr, spec, s_read=1.0, t_attn=2.5)
    assert acc[ll.A_LATE] == 0 and acc[ll.A_USEFUL] == 1 and acc[ll.A_DEMAND] == 1


def test_prefetch_overlaps_the_previous_layers_expert_compute():
    """The prefetch for layer l+1 is armed right after layer l's demand reads, so it overlaps layer l's
    expert compute (t_moe) and layer l+1's attention: here it lands only thanks to t_moe."""
    sel = np.array([[[1]], [[2]]], np.uint8)
    pred = np.array([[[NONE]], [[2]]], np.uint8)
    tr = dict(sel=sel[None], pred=pred[None], meta=dict(num_experts=8))
    for spec in (dict(mode=ll.MODE_OFF, c=0, K=1, pf_protect=0, stale=1, no_first=True),
                 dict(mode=ll.MODE_WINDOW, c=1, K=1, pf_protect=0, stale=0, no_first=True)):
        # layer 0: attention to 0.2, demand read to 1.2, arm (prefetch 1.2 -> 2.2), experts to 2.2;
        # layer 1: attention to 2.4 -> expert 2 has landed: free hit, no duplicate read
        acc = run(ll._lat_window, tr, spec, s_read=1.0, t_attn=0.2, t_moe=1.0)
        assert acc[ll.A_USEFUL] == 1 and acc[ll.A_DUP] == 0 and acc[ll.A_LATE] == 0, spec['mode']
        assert acc[ll.A_DEMAND] == 1 and acc[ll.A_PF] == 1
        assert acc[ll.A_TIME] == pytest.approx(3.4) and acc[ll.A_STALL] == pytest.approx(1.0)
    # FK dense hand-off: armed after the dense block's attention share, before its FFN
    spec = dict(mode=ll.MODE_WINDOW, c=1, K=1, pf_protect=1, stale=0, no_first=False)
    pred0 = np.array([[[1]], [[NONE]]], np.uint8)
    tr0 = dict(sel=sel[None], pred=pred0[None], meta=dict(num_experts=8))
    # dense 2.0 ms split 1:1 (t_attn = t_moe): arm at 1.0, read 1.0 -> 2.0; layer 0 demand at 2.0 + 0.5
    acc = run(ll._lat_window, tr0, spec, s_read=1.0, t_attn=0.5, t_moe=0.5, t_dense=2.0)
    assert acc[ll.A_USEFUL] == 1 and acc[ll.A_DEMAND] == 1  # expert 2 of layer 1 is a demand read


def test_window_unpublished_prefetch_is_read_twice():
    """Window mode: a requested expert whose prefetch has not landed is read again on the critical path
    (duplicate read); the late copy is discarded when it lands."""
    L, T, k, E = 2, 2, 1, 8
    sel = np.array([[[1], [1]], [[2], [2]]], np.uint8)
    pred = np.array([[[NONE], [NONE]], [[2], [2]]], np.uint8)
    spec = dict(mode=ll.MODE_WINDOW, c=1, K=1, pf_protect=0, stale=0, no_first=True)
    tr = dict(sel=sel[None], pred=pred[None], meta=dict(num_experts=E))
    acc = run(ll._lat_window, tr, spec, s_read=1.0, t_attn=0.2)
    assert acc[ll.A_DUP] == 1 and acc[ll.A_DISC] == 1
    assert acc[ll.A_PF] == 1  # token 1: expert 2 already resident, nothing armed
    assert acc[ll.A_DEMAND] == 2  # expert 1 at t0 and the duplicate of expert 2


def test_sweep_and_cli(tmp_path):
    tr = trace(W=2, T=300, seed=3)
    res = ll.sweep(tr, grid=(8,), bws=(2.0, 1e12), t_layers=(0.5,), windows=1, threads=2)
    assert res['label'] == 'modeled'
    assert {r['io_regime'] for r in res['rows']} == {'overlap', 'bytes'}
    assert all(('shared_bank = on' in r.get('assumes', '')) == r['method'].startswith('om_off') for r in res['rows'])
    rows = {(r['method'], r['precision'], r['bw_gbs']): r for r in res['rows'] if r['io_regime'] == 'overlap'}
    nc = rows[('no_cache', 'bf16', 2.0)]
    # no cache: every requested expert read, bytes per token = L * k * S_e
    assert nc['demand_reads'] == pytest.approx(4 * 4)
    assert nc['bytes_per_token_mb'] == pytest.approx(16 * cs.UNIT_768 * 2 / 1e6)
    for (m, prec, bw), r in rows.items():
        if bw > 1e9:  # compute bound
            assert r['ms_per_token'] == pytest.approx(r['compute_ms'], rel=1e-6)
    path = tmp_path / 'tr.npz'
    np.savez(path, sel=tr['sel'], pred=tr['pred'], meta=np.array(json.dumps(tr['meta'])))
    out = tmp_path / 'lat.json'
    ll.main([str(path), '--out', str(out), '--grid', '8', '--bw', '5', '--t-layer-ms', '1', '--windows', '1',
             '--threads', '1'])
    d = json.load(open(out))
    assert {r['method'] for r in d['rows']} == {'no_cache', 'lru_C8', 'fk_C8_K4', 'om_C8_K4', 'om_off_K4',
                                                 'om_off_K8', 'om_off_nofilter_K4', 'om_off_nofilter_K8'}
    assert {r['io_regime'] for r in d['rows']} == {'overlap', 'bytes'} and len(d['rows']) == 2 * 2 * 8  # precisions x regimes
    ll.main([str(path), '--out', str(out), '--grid', '8', '--bw', '5', '--t-layer-ms', '1', '--windows', '1',
             '--threads', '1', '--io-regime', 'bytes'])
    assert {r['io_regime'] for r in json.load(open(out))['rows']} == {'bytes'}


def test_bytes_regime():
    """Bandwidth-bound regime (FK llama-moe-slot.cpp:94-96): time = compute + all reads * S_e / BW
    + tau per demand batch. Equal to the overlap timeline for K = 0, never faster than it for LES, and
    LES (more bytes than LRU at the same C here) is slower than LRU."""
    tr = trace(seed=4)
    W, L, T = tr['sel'].shape[:3]
    s_read, tau = 0.4, 0.01
    comp = dict(t_attn=0.3, t_moe=0.3, t_sync=0.05, t_dense=0.6, t_head=0.6)
    ms = {}
    for sp in specs():
        acc = run(ll._lat_window, tr, sp, s_read=s_read, tau=tau, **comp)
        ov = ll.summarize(acc, W * T, 1e6, s_read, tau, 'overlap')
        by = ll.summarize(acc, W * T, 1e6, s_read, tau, 'bytes')
        reads = (acc[ll.A_DEMAND] + acc[ll.A_PF]) / (W * T)
        assert by['ms_per_token'] == pytest.approx(ov['compute_ms'] + reads * s_read
                                                   + acc[ll.A_BATCH] / (W * T) * tau)
        assert by['io_ms'] == pytest.approx(ov['io_ms']) and by['io_ms'] == pytest.approx(reads * s_read)
        if sp['K'] == 0:
            assert by['ms_per_token'] == pytest.approx(ov['ms_per_token'])
        else:
            assert by['ms_per_token'] >= ov['ms_per_token'] - 1e-9, sp['method']
        ms[sp['method']] = (ov['ms_per_token'], by['ms_per_token'], reads)
    for C in (8, 16):
        lru, fk = ms[f'lru_C{C}'], ms[f'fk_C{C}_K4']
        assert fk[2] > lru[2] and fk[1] > lru[1]
    with pytest.raises(ValueError):
        ll.summarize(acc, 1, 1.0, 0.1, 0.0, 'other')
