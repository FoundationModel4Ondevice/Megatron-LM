#!/usr/bin/env python3
"""Trace-driven decode-latency model for expert offloading. Every number it prints is MODELED, not
measured: it replays the real routing trace (route_trace.py npz) through a cache + one storage device +
an async prefetch worker with stated device parameters. Same code for every method.

  python les_latency.py <trace.npz> --out lat.json [--grid 8,16,32] [--bw 1,2,5,10]
                        [--t-layer-ms 0.1,0.3,1,3] [--windows 32] [--threads 32]
                        [--io-regime overlap|bytes|both]

Methods (rows):
  no_cache         no expert cache: every requested expert read every token, synchronously
  lru_C{C}         per-layer LRU of C slots, misses read synchronously, no prefetch
  fk_C{C}_K{K}     LES, FK semantics (tc-mb/llama.cpp-omni@410b7f1): window c + K = C, prefetch
                   eviction protects the prediction, first MoE layer predicted from the dense block
  om_C{C}_K{K}     LES, pure OM (OpenBMB/llama.cpp-omni@a64932e): oldest-unclaimed prefetch eviction,
                   no first-MoE-layer prediction
  om_off_K{K}      OM with the decode window off (no cross-token cache): the worker reads the top-K
                   prediction into the ping-pong tail; source-faithful stale residency filter
                   (cache_sim._les_off_layers). Assumes OM shared_bank = on (slot tensors are views of
                   one bank, OM llama-moe-slot.cpp:652-659): only then is a layer's map cleared per step
                   (:2390 shared_bank && !window_mode)
  om_off_nofilter_K{K}  the same with that filter disabled (decomposition; same shared-bank assumption)

Event model, per token t (batch 1, decode):
  1. dense block + embedding: t_dense compute, split like a MoE layer: attention part, then (FK only)
     the dense block's prediction for the first MoE layer is armed (FK hand-off, computed from the
     dense block's ffn_norm before its FFN, FK minicpm5-moe.cpp:486-495), then the dense FFN part.
  2. per MoE layer l:
     a. attention + router: t_attn compute.
     b. process(l): t_sync host overhead (OM llama-moe-slot.h:49, ~3.5 ms / 40 layers).
        Window mode: prefetched experts of layer l whose read has completed are published (MRU).
        Window off: take(): the prefetch batch for l is used only if it targeted l AND has completely
        finished (OM take() :326-344); otherwise none of it is used.
     c. demand: requested experts that are neither resident nor published are read synchronously
        (critical path). A requested expert whose prefetch read is still in flight is read AGAIN by the
        main path (duplicate read, OM :304-322); the late prefetch copy is discarded when it lands
        (publish_slot_in_window :870-878). Demand eviction: two-pass LRU (pass 0 keeps the prediction
        made for this layer), never a slot claimed by an in-flight prefetch.
     d. arm(l+1), right after layer l's demand reads (OM process() :2600-2629): the prediction for l+1 is
        filtered by l+1's residency and armed only if the worker is idle (drop-if-busy, OM arm()
        :352-395). The worker claims slots at arm time (prefetch eviction per variant) and reads the
        experts back to back, overlapped with e. and with layer l+1's attention.
     e. expert compute: t_moe (fixed per layer; FFN of k routed + shared experts).
  3. head: t_head compute.
Storage device: ONE server of bandwidth BW (aggregate effective bandwidth of all preadv threads).
Reads are served per expert, S_e / BW each. A demand batch waits for the prefetch expert currently in
service (non-preemptive at expert granularity), then runs n * S_e / BW + tau; prefetch experts not
started yet are pushed back behind it (demand priority).
I/O regimes (--io-regime overlap|bytes|both, default both; every row carries io_regime):
  overlap  the event timeline above: prefetch reads overlap compute, demand reads are on the critical
           path. The single device only gives time >= total bytes / BW (a lower bound); prefetch bytes
           cost nothing while the device would otherwise be idle. This is the optimistic regime.
  bytes    bandwidth-bound (les_prep.md: "prefetch and demand share BW and time follows total bytes"):
           no read overlaps compute, ms/token = compute + (demand + prefetch reads) * S_e / BW
           + tau * demand batches. FK llama-moe-slot.cpp:94-96 reports that on-device decode time
           "tracks total bytes read, not critical-path bytes"; this row models that observation.
           The read counts (incl. dropped arms and duplicate reads) come from the same overlap replay;
           stall_ms is then all I/O time. For K = 0 (LRU, no-cache) both regimes are identical; for
           LES bytes >= overlap (a demand batch waits at most for one in-service prefetch expert, which
           is counted in the bytes). With tau = 0 and the same compute, LES is slower than LRU in this
           regime exactly when it reads more bytes per token (it does at every point of our sweep).
  Every row also carries io_ms (all reads * S_e / BW) and io_exceeds_compute (io_ms > compute_ms).
Assumptions / simplifications (stated in the paper as "modeled"):
  * compute times are parameters (device compute for our model is unknown): per MoE layer t_layer is
    split t_attn = attn_frac * t_layer, t_moe = (1 - attn_frac) * t_layer; t_dense = t_head = t_layer
    (the dense block split the same way around the FK hand-off);
  * no compute/IO contention beyond the shared device; IO threads only change the effective BW;
  * no MATMUL_SPLIT reordering (upstream default off), no prewarm, no speculative decoding, no prefill:
    caches start empty at every reset (window), like cache_sim --reset window;
  * expert bytes S_e: bf16 (2 bytes/param, 5.90 MB/expert for the 768-wide expert) and a Q4_K-equivalent
    (4.5 bits/param, 1.66 MB/expert); the non-expert weights are resident and not read.
Sanity (tests/test_les_latency.py): BW -> infinity gives compute-bound time and the ideal-overlap counts
of cache_sim exactly; zero compute gives bytes / BW for LRU and no-cache; the bytes regime equals the
overlap regime for K = 0 and is >= it for LES.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Dict, List, Sequence

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cache_sim as cs  # noqa: E402

njit = cs.njit
NONE = cs.NONE
MAXJ = cs.LES_MAX_DEPTH
MODE_WINDOW = 0  # per-layer window of c + K slots (LRU when K = 0)
MODE_OFF = 1     # decode window off, no cross-token cache (no-cache when K = 0)
# accumulator slots
A_TIME, A_COMPUTE, A_STALL, A_DEMAND, A_PF, A_DUP, A_ARMS, A_DROP, A_USEFUL, A_WASTED, A_LATE, A_DISC, \
    A_BATCH = range(13)
NACC = 13
IO_REGIMES = ('overlap', 'bytes')


@njit
def _lat_window(sel, pred, reset, mode, c, K, E, pf_protect, stale_filter, s_read, tau,
                t_attn, t_moe, t_sync, t_dense, t_head, acc):
    # the dense block is split like a MoE layer: t_attn / (t_attn + t_moe) of it before the FK hand-off
    """One window. sel [L, T, k], pred [L, T, K] (already masked per variant). Times in ms.
    Accumulates into acc[NACC] (see A_*)."""
    L, T, k = sel.shape
    cap = c + K
    stamp = np.full((L, E), -1, np.int64)      # resident: LRU stamp; -1 = not resident
    infl = np.zeros((L, E), np.bool_)          # slot claimed by the in-flight / unpublished prefetch
    unused = np.zeros((L, E), np.bool_)        # prefetched, not demanded yet
    prot = np.full((L, E), -1, np.int64)       # token of the latest prediction for this layer
    prev = np.zeros((L, E), np.bool_)          # window off: the layer's map from its previous step
    size = np.zeros(L, np.int64)
    inp = np.zeros(E, np.bool_)
    req = np.zeros(E, np.bool_)
    jexp = np.full(MAXJ, -1, np.int64)
    jstart = np.zeros(MAXJ, np.float64)
    jdone = np.zeros(MAXJ, np.float64)
    jn = 0
    jl = -1          # target layer of the current job (-1 = consumed / none)
    busy_until = -1.0
    clock = 0
    now = 0.0
    for t in range(T):
        if reset[t]:
            for l in range(L):
                for e in range(E):
                    if (stamp[l, e] >= 0 and unused[l, e]) or infl[l, e]:
                        acc[A_WASTED] += 1
                    stamp[l, e] = -1
                    infl[l, e] = False
                    unused[l, e] = False
                    prev[l, e] = False
                size[l] = 0
            jn = 0
            jl = -1
            busy_until = -1.0
        tot = t_attn + t_moe
        t_dense_pre = t_dense * (t_attn / tot) if tot > 0 else 0.0
        now += t_dense_pre
        acc[A_COMPUTE] += t_dense_pre
        for step in range(L + 1):
            # ---------------- arm(target) ----------------
            # step 0: FK dense hand-off (pred[0] is masked for OM); step l + 1: after layer l's demand
            tgt = step
            if K > 0 and tgt < L and (step > 0 or mode == MODE_WINDOW):
                n_need = 0
                for e in range(E):
                    inp[e] = False
                for j in range(K):
                    e = pred[tgt, t, j]
                    if e == NONE:
                        continue
                    if mode == MODE_WINDOW:
                        prot[tgt, e] = t
                    if inp[e]:
                        continue
                    if mode == MODE_WINDOW:
                        if stamp[tgt, e] >= 0 or infl[tgt, e]:
                            continue
                    elif stale_filter and prev[tgt, e]:
                        continue
                    inp[e] = True
                    n_need += 1
                if n_need > 0:
                    if busy_until > now:
                        acc[A_DROP] += 1
                    else:
                        # publish what the previous job left in its window (all of it has landed)
                        if mode == MODE_WINDOW and jl >= 0:
                            for j in range(jn):
                                e = jexp[j]
                                if infl[jl, e]:
                                    infl[jl, e] = False
                                    if stamp[jl, e] >= 0:
                                        size[jl] -= 1
                                        acc[A_DISC] += 1
                                    else:
                                        stamp[jl, e] = clock
                                        clock += 1
                                        unused[jl, e] = True
                        elif mode == MODE_OFF and jl >= 0:
                            acc[A_WASTED] += jn   # never taken
                        jn = 0
                        jl = tgt
                        for j in range(K):
                            e = pred[tgt, t, j]
                            if e == NONE or not inp[e]:
                                continue
                            inp[e] = False
                            jexp[jn] = e
                            jstart[jn] = now + jn * s_read
                            jdone[jn] = now + (jn + 1) * s_read
                            jn += 1
                            if mode == MODE_WINDOW:
                                infl[tgt, e] = True
                                size[tgt] += 1
                        busy_until = now + jn * s_read
                        acc[A_ARMS] += 1
                        acc[A_PF] += jn
                        if mode == MODE_WINDOW:
                            while size[tgt] > cap:
                                best = -1
                                bstamp = 1 << 62
                                for e in range(E):
                                    s = stamp[tgt, e]
                                    ok = (prot[tgt, e] != t) if pf_protect else True
                                    if s >= 0 and ok and s < bstamp:
                                        bstamp = s
                                        best = e
                                if best < 0:
                                    for e in range(E):
                                        s = stamp[tgt, e]
                                        if s >= 0 and s < bstamp:
                                            bstamp = s
                                            best = e
                                if unused[tgt, best]:
                                    acc[A_WASTED] += 1
                                    unused[tgt, best] = False
                                stamp[tgt, best] = -1
                                size[tgt] -= 1
            # after the arm: the dense FFN (step 0) or layer step-1's expert compute
            dt = (t_dense - t_dense_pre) if step == 0 else t_moe
            now += dt
            acc[A_COMPUTE] += dt
            if step == L:
                break
            # ---------------- layer l ----------------
            l = step
            now += t_attn + t_sync
            acc[A_COMPUTE] += t_attn + t_sync
            n_miss = 0
            for e in range(E):
                req[e] = False
            if mode == MODE_WINDOW:
                if jl == l:  # publish the landed part of this layer's prefetch
                    for j in range(jn):
                        e = jexp[j]
                        if infl[l, e] and jdone[j] <= now:
                            infl[l, e] = False
                            if stamp[l, e] >= 0:  # the main path read it meanwhile: discard
                                size[l] -= 1
                                acc[A_DISC] += 1
                            else:
                                stamp[l, e] = clock
                                clock += 1
                                unused[l, e] = True
                first = clock
                for j in range(k):
                    e = sel[l, t, j]
                    if e == NONE or req[e]:
                        continue
                    req[e] = True
                    if stamp[l, e] >= 0:
                        if unused[l, e]:
                            acc[A_USEFUL] += 1
                    else:
                        n_miss += 1
                        size[l] += 1
                        if infl[l, e]:
                            acc[A_DUP] += 1
                    unused[l, e] = False
                    stamp[l, e] = clock
                    clock += 1
                while size[l] > cap:
                    best = -1
                    bstamp = 1 << 62
                    for e in range(E):
                        s = stamp[l, e]
                        if s >= 0 and s < first and prot[l, e] != t and s < bstamp:
                            bstamp = s
                            best = e
                    if best < 0:
                        for e in range(E):
                            s = stamp[l, e]
                            if s >= 0 and s < first and s < bstamp:
                                bstamp = s
                                best = e
                    if unused[l, best]:
                        acc[A_WASTED] += 1
                        unused[l, best] = False
                    stamp[l, best] = -1
                    size[l] -= 1
            else:
                for e in range(E):
                    inp[e] = False
                if jl == l:
                    if busy_until <= now:
                        for j in range(jn):
                            inp[jexp[j]] = True
                    else:
                        acc[A_LATE] += 1
                        acc[A_WASTED] += jn
                    jl = -1
                for e in range(E):
                    prev[l, e] = False
                for j in range(k):
                    e = sel[l, t, j]
                    if e == NONE or req[e]:
                        continue
                    req[e] = True
                    prev[l, e] = True
                    if inp[e]:
                        acc[A_USEFUL] += 1
                    else:
                        n_miss += 1
                for e in range(E):
                    if inp[e] and not req[e]:
                        acc[A_WASTED] += 1
            # synchronous demand reads on the shared device
            if n_miss > 0:
                start = now
                for j in range(jn):
                    if jstart[j] < now and jdone[j] > now:
                        start = jdone[j]
                d = n_miss * s_read + tau
                end = start + d
                for j in range(jn):
                    if jstart[j] >= now:
                        jstart[j] += d
                        jdone[j] += d
                if jn > 0 and jdone[jn - 1] > busy_until:
                    busy_until = jdone[jn - 1]
                acc[A_STALL] += end - now
                acc[A_DEMAND] += n_miss
                acc[A_BATCH] += 1
                now = end
        now += t_head
        acc[A_COMPUTE] += t_head
    # prefetched experts never demanded before the end
    for l in range(L):
        for e in range(E):
            if stamp[l, e] >= 0 and unused[l, e]:
                acc[A_WASTED] += 1
    acc[A_TIME] += now


def method_specs(k: int, grid: Sequence[int], les_k: Sequence[int] = (4,), om_k: Sequence[int] = (4, 8),
                 off_k: Sequence[int] = (4, 8), pred_width: int = 8) -> List[dict]:
    """Rows of the latency table (see the module docstring). Only runtime configs: c >= k."""
    rows = [dict(method='no_cache', mode=MODE_OFF, c=0, K=0, pf_protect=0, no_first=True, stale=1, C=0)]
    for C in grid:
        rows.append(dict(method=f'lru_C{C}', mode=MODE_WINDOW, c=C, K=0, pf_protect=0, no_first=True,
                         stale=0, C=C))
        for K in les_k:
            if K <= k and C - K >= k and K <= pred_width:
                rows.append(dict(method=f'fk_C{C}_K{K}', mode=MODE_WINDOW, c=C - K, K=K, pf_protect=1,
                                 no_first=False, stale=0, C=C))
        for K in om_k:
            if C - K >= k and K <= pred_width:
                rows.append(dict(method=f'om_C{C}_K{K}', mode=MODE_WINDOW, c=C - K, K=K, pf_protect=0,
                                 no_first=True, stale=0, C=C))
    for K in off_k:
        if K <= pred_width:
            rows.append(dict(method=f'om_off_K{K}', mode=MODE_OFF, c=0, K=K, pf_protect=0, no_first=True,
                             stale=1, C=0, assumes=cs.OM_OFF_ASSUMES))
            rows.append(dict(method=f'om_off_nofilter_K{K}', mode=MODE_OFF, c=0, K=K, pf_protect=0,
                             no_first=True, stale=0, C=0, assumes=cs.OM_OFF_ASSUMES))
    return rows


def run_one(sel, pred, resets, spec: dict, E: int, s_read: float, tau: float, t_attn: float, t_moe: float,
            t_sync: float, t_dense: float, t_head: float, preds_cache: Dict = None) -> np.ndarray:
    """Sum of the accumulators over windows for one method / device point. sel [W, L, T, k]."""
    W, L, T = sel.shape[:3]
    K = spec['K']
    acc = np.zeros(NACC, np.float64)
    key = (K, spec['no_first'])
    for w in range(W):
        if K == 0:
            p = np.full((L, T, 0), NONE, np.uint8)
        elif preds_cache is not None and (w,) + key in preds_cache:
            p = preds_cache[(w,) + key]
        else:
            p = cs.les_pred(pred[w], K, spec['no_first'])
            if preds_cache is not None:
                preds_cache[(w,) + key] = p
        _lat_window(np.ascontiguousarray(sel[w]), p, resets[w], spec['mode'], spec['c'], K, E,
                    spec['pf_protect'], spec['stale'], s_read, tau, t_attn, t_moe, t_sync, t_dense, t_head,
                    acc)
    return acc


def summarize(acc: np.ndarray, ntok: int, expert_bytes: float, s_read: float = 0.0, tau: float = 0.0,
              io_regime: str = 'overlap') -> dict:
    """Per-token metrics of one replay under one I/O regime (module docstring). s_read = S_e / BW in ms."""
    per = acc / ntok
    io_ms = (per[A_DEMAND] + per[A_PF]) * s_read
    if io_regime == 'overlap':
        ms, stall = per[A_TIME], per[A_STALL]
    elif io_regime == 'bytes':
        stall = io_ms + per[A_BATCH] * tau
        ms = per[A_COMPUTE] + stall
    else:
        raise ValueError(io_regime)
    return dict(io_regime=io_regime, ms_per_token=float(ms), tok_s=float(1e3 / ms) if ms > 0 else float('inf'),
                compute_ms=float(per[A_COMPUTE]), stall_ms=float(stall), io_ms=float(io_ms),
                io_exceeds_compute=bool(io_ms > per[A_COMPUTE]),
                bytes_per_token_mb=float((per[A_DEMAND] + per[A_PF]) * expert_bytes / 1e6),
                demand_reads=float(per[A_DEMAND]), prefetch_reads=float(per[A_PF]),
                duplicate_reads=float(per[A_DUP]), arms=float(per[A_ARMS]), dropped_arms=float(per[A_DROP]),
                prefetch_useful=float(per[A_USEFUL]), prefetch_wasted=float(per[A_WASTED]),
                late_jobs=float(per[A_LATE]), discarded_late=float(per[A_DISC]))


def sweep(trace: dict, grid=(8, 16, 32), bws=(1.0, 2.0, 5.0, 10.0), t_layers=(0.1, 0.3, 1.0, 3.0),
          attn_frac: float = 0.5, t_sync: float = 0.0875, tau: float = 0.0, expert_bytes=None,
          les_k=(4,), om_k=(4, 8), off_k=(4, 8), windows: int = 0, threads: int = 1,
          io_regimes=IO_REGIMES) -> dict:
    meta = trace['meta']
    sel = trace['sel']
    pred = trace.get('pred')
    if windows:
        sel = sel[:windows]
        pred = None if pred is None else pred[:windows]
    W, L, T, k = sel.shape
    E = int(meta['num_experts'])
    unit = int(meta['unit_params'])
    if expert_bytes is None:
        expert_bytes = {'bf16': unit * 2.0, 'q4k_equiv': unit * 4.5 / 8}
    resets = np.stack([cs.reset_mask(None, T, 'window') for _ in range(W)])
    specs = method_specs(k, grid, les_k, om_k, off_k, 0 if pred is None else pred.shape[-1])
    if pred is None:
        specs = [s for s in specs if s['K'] == 0]
        pred = np.full((W, L, T, 0), NONE, np.uint8)
    preds_cache: Dict = {}
    for spec in specs:  # build the masked predictions once (shared read-only by the threads)
        if spec['K']:
            for w in range(W):
                key = (w, spec['K'], spec['no_first'])
                if key not in preds_cache:
                    preds_cache[key] = cs.les_pred(pred[w], spec['K'], spec['no_first'])
    jobs = []
    for prec, sb in expert_bytes.items():
        for bw in bws:
            for tl in t_layers:
                for spec in specs:
                    jobs.append((prec, sb, bw, tl, spec))
    ntok = W * T

    def work(job):
        prec, sb, bw, tl, spec = job
        s_read = sb / (bw * 1e9) * 1e3 if bw > 0 else 0.0
        acc = run_one(sel, pred, resets, spec, E, s_read, tau, attn_frac * tl, (1 - attn_frac) * tl, t_sync,
                      tl, tl, preds_cache)
        return [dict(method=spec['method'], C=spec['C'], c=spec['c'], K=spec['K'], precision=prec,
                     expert_bytes=sb, bw_gbs=bw, t_layer_ms=tl, **summarize(acc, ntok, sb, s_read, tau, reg),
                     **({'assumes': spec['assumes']} if 'assumes' in spec else {}))
                for reg in io_regimes]

    t0 = time.time()
    if threads > 1:
        with ThreadPoolExecutor(threads) as ex:
            rows = [r for rs in ex.map(work, jobs) for r in rs]
    else:
        rows = [r for j in jobs for r in work(j)]
    return dict(label='modeled', windows=W, tokens_per_window=T, num_moe_layers=L, topk=k,
                params=dict(attn_frac=attn_frac, t_sync_ms=t_sync, io_latency_ms=tau,
                            t_dense_ms='= t_layer', t_head_ms='= t_layer', expert_bytes=expert_bytes,
                            bw_gbs=list(bws), t_layer_ms=list(t_layers), io_regimes=list(io_regimes)),
                methods=[{k_: v for k_, v in s.items()} for s in specs], rows=rows,
                sec=round(time.time() - t0, 1), numba=cs.HAVE_NUMBA)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('trace')
    ap.add_argument('--out', required=True)
    ap.add_argument('--grid', default='8,16,32')
    ap.add_argument('--bw', default='1,2,5,10', help='storage bandwidth sweep, GB/s')
    ap.add_argument('--t-layer-ms', default='0.1,0.3,1,3', help='compute per MoE layer sweep, ms')
    ap.add_argument('--attn-frac', type=float, default=0.5)
    ap.add_argument('--t-sync-ms', type=float, default=0.0875)
    ap.add_argument('--io-latency-ms', type=float, default=0.0)
    ap.add_argument('--fk-k', default='4')
    ap.add_argument('--om-k', default='4,8')
    ap.add_argument('--off-k', default='4,8')
    ap.add_argument('--windows', type=int, default=32, help='first N windows (0 = all)')
    ap.add_argument('--io-regime', default='both', choices=('overlap', 'bytes', 'both'),
                    help='overlap: prefetch overlaps compute; bytes: time = compute + all bytes / BW')
    ap.add_argument('--threads', type=int, default=16)
    a = ap.parse_args(argv)
    ints = lambda s: [int(x) for x in s.split(',') if x]  # noqa: E731
    floats = lambda s: [float(x) for x in s.split(',') if x]  # noqa: E731
    res = sweep(cs.load_trace(a.trace), grid=ints(a.grid), bws=floats(a.bw), t_layers=floats(a.t_layer_ms),
                attn_frac=a.attn_frac, t_sync=a.t_sync_ms, tau=a.io_latency_ms, les_k=ints(a.fk_k),
                om_k=ints(a.om_k), off_k=ints(a.off_k), windows=a.windows, threads=a.threads,
                io_regimes=IO_REGIMES if a.io_regime == 'both' else (a.io_regime,))
    with open(a.out + '.tmp', 'w') as f:
        json.dump(res, f, indent=1)
    os.replace(a.out + '.tmp', a.out)
    print(f"[les_latency] {a.out} (modeled; {res['windows']} windows, {res['sec']} s)", file=sys.stderr)
    return res


if __name__ == '__main__':
    main()
