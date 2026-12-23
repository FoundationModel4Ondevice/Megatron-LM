#!/usr/bin/env python3
"""Offline expert-cache simulator over routing traces (route_trace.py / bench_eval.py --bench-modes routetrace).

  python cache_sim.py <trace.npz> [--out sim.json] [--grid 4,8,16,32] [--les-k 4,8] [--reset window|bos]
                      [--steady-from 512] [--expected-params expected_params.json --param-key token]
                      [--les-variant fk|om|both] [--les-no-first 0|1] [--les-off-k 4,8]

LES rows (grid[*].les, one per variant / c / K; the semantics are written to ``les_semantics``):
  fk_K{K}          tc-mb/llama.cpp-omni@410b7f1 (FK): prefetch eviction protects the prediction, first
                   MoE layer predicted from the dense block, K <= top-k (FK truncates the prediction)
  fk_nofirst_K{K}  FK without the first-MoE-layer prediction (sensitivity, --les-no-first 1)
  om_K{K}          OpenBMB/llama.cpp-omni@a64932e (OM, pure): oldest-unclaimed prefetch eviction AND no
                   first-MoE-layer prediction, K <= 16
  om_evict_K{K}    OM prefetch eviction with the first-layer prediction (decomposition)
  Window c = slots - K. Only runtime configs are emitted: c <= 0 is the decode-window-off mode
  (top-level ``les_window_off``: om_off_K{K}, om_off_nofilter_K{K}, plus the ``no_cache`` baseline;
  the om_off rows assume OM shared_bank = on, see _les_off_layers);
  1 <= c < top-k is clamped up to top-k (``clamped``; the window then exceeds the budget).

CPU only: numpy, numba if importable (otherwise the same kernels run as plain Python: fine for tests,
slow for a full 128 x 8192 trace). Protocol: research/eval/MEASUREMENT.md.

Trace (npz written by route_trace.save_trace):
  sel      uint8 [W, L, T, k]  routed experts actually selected per real token and MoE layer, ordered by
                               gate weight (slot 0 = largest); 255 = no expert (shared-only rows)
  pred     uint8 [W, L, T, K]  optional, LES lookahead prediction for MoE layer l at token t (made from
                               the previous layer's MoE input), top-K by biased score; 255 = none
  top1_g   uint8 [W, L, T]     optional, argmax of the normalised gate distribution g (StickyMoE SR)
  top1_b   uint8 [W, L, T]     optional, argmax of the biased selection score (the actual top-1)
  tokens  int32 [W, T]        input token ids (BOS = 128000 marks a document start)
  meta     json string         num_experts, topk, unit/total/routed params, ...

Conventions (one rule for every method):
* Request at (t, l): R = set of selected experts. Loads m = |R \\ D| (unique misses); then R is admitted
  (all of R resident). Requests run token by token, MoE layer 1 -> L.
* Caches start empty at every window (``--reset window``) or also at every document start
  (``--reset bos``: positions whose input token is BOS).
* Per-layer cache of ``slots`` experts per layer (main); per-layer Belady/MIN (lower bound);
  global byte pool of ``slots * L`` experts shared by all layers (robustness).
* Denominator: real tokens T (rows with no expert still count as tokens).
* Cold fill = a load into a free slot; replacement = a load that evicted something (= evictions).
* NFE = (1/pairs) sum_t sum_l |R_t \\ R_{t-1}| over adjacent pairs inside a reset segment. Under LRU with
  slots = k and exactly k experts per row, replacements == NFE * pairs exactly.
* Peak resident = always-resident params + max_t (resident experts) * unit (+ LES window incl. prefetch).
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
from typing import Dict, List, Optional, Sequence

import numpy as np

try:  # pragma: no cover - depends on the environment
    import numba

    njit = numba.njit(cache=False, nogil=True)
    HAVE_NUMBA = True
except Exception:  # pragma: no cover
    HAVE_NUMBA = False

    def njit(f):
        return f


NONE = 255
BOS = 128000
BF16_BYTES = 2
# Reference model of the matched-bytes grid: Token MoE 1:23 (expected_params.json "token":
# total 4,754,951,424 - 23 * 64 * 2,949,120 routed = 413,846,784 always resident).
REF_NONROUTED = 413_846_784
REF_LAYERS = 23
UNIT_768 = 3 * 1280 * 768  # one 768-wide SwiGLU expert = 2,949,120 params


# ------------------------------------------------------------------------------------------------
# kernels (one window; numba-compiled when available)
# ------------------------------------------------------------------------------------------------
@njit
def _lru_layers(sel, reset, slots, num_experts, steady_from, loads, evicts, steady, cold):
    """Per-layer LRU, ``slots`` per layer. sel [L, T, k] uint8. Accumulates per-layer counts into
    loads/evicts/steady/cold [L]. Returns the peak number of resident experts (sum over layers)."""
    L, T, k = sel.shape
    stamp = np.full((L, num_experts), -1, np.int64)  # -1 = not resident
    size = np.zeros(L, np.int64)
    clock = 0
    peak = 0
    for t in range(T):
        if reset[t]:
            stamp[:, :] = -1
            size[:] = 0
        total = 0
        for l in range(L):
            first = clock
            nreq = 0
            for j in range(k):
                e = sel[l, t, j]
                if e == NONE:
                    continue
                nreq += 1
                if stamp[l, e] < 0:
                    loads[l] += 1
                    if t >= steady_from:
                        steady[l] += 1
                    size[l] += 1
                stamp[l, e] = clock
                clock += 1
            while size[l] > slots:
                # least recently used among residents not requested at this step
                best = -1
                bstamp = 1 << 62
                for e in range(num_experts):
                    s = stamp[l, e]
                    if s >= 0 and s < first and s < bstamp:
                        bstamp = s
                        best = e
                stamp[l, best] = -1
                size[l] -= 1
                evicts[l] += 1
            total += size[l]
        if total > peak:
            peak = total
    for l in range(L):
        cold[l] = loads[l] - evicts[l]
    return peak


@njit
def _lru_global(sel, reset, capacity, num_experts, steady_from, loads, evicts, steady, cold):
    """One LRU pool of ``capacity`` experts shared by all layers (node = l * E + e), doubly linked
    list (MRU at head). Same accumulation as _lru_layers; evictions are charged to the requesting
    layer. Returns the peak number of resident experts."""
    L, T, k = sel.shape
    n = L * num_experts
    prev = np.full(n, -1, np.int64)
    nxt = np.full(n, -1, np.int64)
    inc = np.zeros(n, np.bool_)
    head = -1
    tail = -1
    size = 0
    peak = 0
    for t in range(T):
        if reset[t]:
            for i in range(n):
                inc[i] = False
                prev[i] = -1
                nxt[i] = -1
            head = -1
            tail = -1
            size = 0
        for l in range(L):
            for j in range(k):
                e = sel[l, t, j]
                if e == NONE:
                    continue
                node = l * num_experts + e
                if inc[node]:
                    # unlink
                    p = prev[node]
                    q = nxt[node]
                    if p >= 0:
                        nxt[p] = q
                    else:
                        head = q
                    if q >= 0:
                        prev[q] = p
                    else:
                        tail = p
                else:
                    loads[l] += 1
                    if t >= steady_from:
                        steady[l] += 1
                    inc[node] = True
                    size += 1
                # push front
                prev[node] = -1
                nxt[node] = head
                if head >= 0:
                    prev[head] = node
                head = node
                if tail < 0:
                    tail = node
            while size > capacity:
                v = tail
                p = prev[v]
                tail = p
                if p >= 0:
                    nxt[p] = -1
                else:
                    head = -1
                prev[v] = -1
                nxt[v] = -1
                inc[v] = False
                size -= 1
                evicts[l] += 1
            if size > peak:
                peak = size
    for l in range(L):
        cold[l] = loads[l] - evicts[l]
    return peak


@njit
def _belady_layers(sel, reset, slots, num_experts, steady_from, loads, evicts, steady, cold):
    """Per-layer Belady/MIN: on overflow evict the resident (not requested now) whose next request is
    farthest in the future (never = infinity); future requests do not look past the next reset."""
    L, T, k = sel.shape
    INF = 1 << 62
    peak_sizes = np.zeros(T, np.int64)
    for l in range(L):
        # next request time of the expert in slot j at t (within the reset segment)
        nxt_use = np.full((T, k), INF, np.int64)
        last = np.full(num_experts, INF, np.int64)
        for t in range(T - 1, -1, -1):
            for j in range(k):
                e = sel[l, t, j]
                if e != NONE:
                    nxt_use[t, j] = last[e]
            for j in range(k):
                e = sel[l, t, j]
                if e != NONE:
                    last[e] = t
            if reset[t]:
                for e in range(num_experts):
                    last[e] = INF
        res = np.zeros(num_experts, np.bool_)
        nu = np.full(num_experts, INF, np.int64)
        cur = np.full(num_experts, -1, np.int64)
        size = 0
        for t in range(T):
            if reset[t]:
                res[:] = False
                size = 0
            for j in range(k):
                e = sel[l, t, j]
                if e == NONE:
                    continue
                if not res[e]:
                    res[e] = True
                    size += 1
                    loads[l] += 1
                    if t >= steady_from:
                        steady[l] += 1
                nu[e] = nxt_use[t, j]
                cur[e] = t
            while size > slots:
                best = -1
                bnu = -1
                for e in range(num_experts):
                    if res[e] and cur[e] != t and nu[e] > bnu:
                        bnu = nu[e]
                        best = e
                res[best] = False
                size -= 1
                evicts[l] += 1
            peak_sizes[t] += size
        cold[l] = loads[l] - evicts[l]
    peak = 0
    for t in range(T):
        if peak_sizes[t] > peak:
            peak = peak_sizes[t]
    return peak


@njit
def _les_core(sel, pred, reset, c, K, num_experts, steady_from, pf_protect,
              crit, pf_loads, pf_useful, pf_wasted, evicts, steady):
    """LES (Lookahead Expert Scheduling) per layer: window of c + K slots, one LRU shared by cache and
    prefetch (upstream default LLAMA_MOE_PREFETCH_UNIFIED=1). At token t, layer l: (1) prefetch the
    top-K prediction for (t, l) that is not resident (inserted as MRU); (2) demand R: misses are
    critical-path loads; eviction pass 0 skips R and the prediction made for this layer ("keep"), pass 1
    only R. A prefetched expert evicted (or still unused at the end/reset) before any demand hit is
    wasted. Prefetch eviction (when the window overflows in (1)):
      pf_protect = 1  FK (tc-mb/llama.cpp-omni@410b7f1 llama-moe-slot.cpp:1204-1245,1276-1294): the
                      oldest slot not in the prediction set
      pf_protect = 0  OM (OpenBMB/llama.cpp-omni@a64932e claim_slot_in_window, llama-moe-slot.cpp:
                      821-866): the oldest slot not claimed by this prefetch batch, no prediction
                      protection (a predicted but resident, old expert can be evicted)
    Prefetches land before the layer runs (ideal overlap; les_latency.py models timing).
    Returns the peak resident experts."""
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
                    ok = (prot[e] != t) if pf_protect else (s < first)
                    if s >= 0 and ok and s < bstamp:
                        bstamp = s
                        best = e
                if best < 0:  # FK: cannot happen while cap >= K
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


@njit
def _les_layers(sel, pred, reset, c, K, num_experts, steady_from,
                crit, pf_loads, pf_useful, pf_wasted, evicts, steady):
    """FK LES (prefetch eviction protects the prediction): the original kernel's signature."""
    return _les_core(sel, pred, reset, c, K, num_experts, steady_from, 1,
                     crit, pf_loads, pf_useful, pf_wasted, evicts, steady)


@njit
def _les_off_layers(sel, pred, reset, K, num_experts, stale_filter, crit, pf_loads, pf_useful, pf_wasted):
    """OM LES with the decode window OFF (LLAMA_MOE_DECODE_WINDOW unset or <= 0; OM llama-model.cpp:
    2103-2125): no cross-token expert cache. SHARED BANK ASSUMED: OM clears a layer's map at the start
    of its own process() only if shared_bank && !window_mode (OM llama-moe-slot.cpp:2390-2391);
    shared_bank is on when the slot tensors are views of one bank (:652-659). Without a shared bank the
    per-step clear does not run (the other clears are only at park :2120 and at window entry
    :2365-2368), so the layer map carries across tokens: that case is NOT modelled here (nor is the stale
    filter below). With it, every MoE layer's map is cleared per step; the lookahead worker reads the top-K
    prediction for layer l (armed at layer l-1, after its demand reads) into a ping-pong tail of the
    shared bank (:117-119, bank_base :138) and process(l) takes them as free hits if requested (take()
    :326-344, :2425-2440). Everything else requested is read on the critical path.
    stale_filter = 1 replays the pre-arm residency filter as the source runs it (:2615-2623, no window
    guard): it drops predicted experts that layer l's map still lists, i.e. layer l's experts of the
    PREVIOUS token (the map is cleared only when layer l runs), so those are read on demand again.
    stale_filter = 0 is the filter disabled (no-op), for decomposition.
    K = 0 is the no-cache baseline (every requested expert read every token). Ideal overlap: every
    armed prefetch completes before its layer runs (les_latency.py models drop-if-busy)."""
    L, T, k = sel.shape
    for l in range(L):
        prev = np.zeros(num_experts, np.bool_)
        inp = np.zeros(num_experts, np.bool_)
        for t in range(T):
            if reset[t]:
                for e in range(num_experts):
                    prev[e] = False
            for e in range(num_experts):
                inp[e] = False
            npf = 0
            for j in range(K):
                e = pred[l, t, j]
                if e == NONE or inp[e]:
                    continue
                if stale_filter and prev[e]:
                    continue
                inp[e] = True
                npf += 1
            pf_loads[l] += npf
            for e in range(num_experts):
                prev[e] = False
            for j in range(k):
                e = sel[l, t, j]
                if e == NONE or prev[e]:
                    continue
                prev[e] = True
                if inp[e]:
                    pf_useful[l] += 1
                else:
                    crit[l] += 1
            for e in range(num_experts):
                if inp[e] and not prev[e]:
                    pf_wasted[l] += 1
    return 0


@njit
def _top1_lru(top1, reset, slots, segment, hits, reqs):
    """StickyMoE CHR: per-layer LRU of ``slots`` over top-1 requests only; the cache is also emptied
    every ``segment`` tokens (0 = only at resets). top1 [L, T] uint8."""
    L, T = top1.shape
    for l in range(L):
        cache = np.full(slots, -1, np.int64)
        age = np.zeros(slots, np.int64)
        clock = 0
        for t in range(T):
            if reset[t] or (segment > 0 and t % segment == 0):
                cache[:] = -1
            e = top1[l, t]
            if e == NONE:
                continue
            reqs[l] += 1
            clock += 1
            found = -1
            for s in range(slots):
                if cache[s] == e:
                    found = s
            if found >= 0:
                hits[l] += 1
                age[found] = clock
                continue
            victim = -1
            for s in range(slots):
                if cache[s] < 0:
                    victim = s
                    break
            if victim < 0:
                victim = 0
                for s in range(1, slots):
                    if age[s] < age[victim]:
                        victim = s
            cache[victim] = e
            age[victim] = clock


# ------------------------------------------------------------------------------------------------
# helpers (numpy)
# ------------------------------------------------------------------------------------------------
def reset_mask(tokens: Optional[np.ndarray], T: int, mode: str) -> np.ndarray:
    """[T] (one window) bool: caches are emptied before token t. Always t = 0."""
    r = np.zeros(T, np.bool_)
    r[0] = True
    if mode == 'bos':
        if tokens is None:
            raise ValueError('--reset bos needs the trace tokens')
        r |= tokens == BOS
    elif mode != 'window':
        raise ValueError(f'unknown reset mode {mode}')
    return r


def as_sets(sel_lt: np.ndarray) -> List[set]:
    return [set(int(e) for e in row if e != NONE) for row in sel_lt]


def nfe_window(sel: np.ndarray, reset: np.ndarray, num_experts: int = NONE):
    """Per-layer sum_t |R_t \\ R_{t-1}| over adjacent pairs in a reset segment, and the pair count.
    sel [L, T, k]."""
    L, T, k = sel.shape
    E = num_experts
    onehot = np.zeros((L, T, E), np.bool_)
    li, ti, ji = np.nonzero(sel != NONE)
    onehot[li, ti, sel[li, ti, ji]] = True
    new = onehot[:, 1:] & ~onehot[:, :-1]  # [L, T-1, E]
    valid = ~reset[1:]
    per_layer = new[:, valid].sum(axis=(1, 2)).astype(np.int64)
    return per_layer, int(valid.sum())


def switch_window(top1: np.ndarray, reset: np.ndarray):
    """Per-layer top-1 switches over adjacent pairs (both with an expert) in a reset segment."""
    a, b = top1[:, :-1], top1[:, 1:]
    ok = (a != NONE) & (b != NONE) & ~reset[1:][None, :]
    return ((a != b) & ok).sum(axis=1).astype(np.int64), ok.sum(axis=1).astype(np.int64)


def prefill_distinct(sel: np.ndarray, n: int) -> np.ndarray:
    """Per-layer number of distinct experts over the first n tokens. sel [L, T, k]."""
    out = np.zeros(sel.shape[0], np.int64)
    for l in range(sel.shape[0]):
        v = sel[l, :n].reshape(-1)
        out[l] = len(np.unique(v[v != NONE]))
    return out


def bootstrap_ci(num: np.ndarray, den: np.ndarray, iters: int = 1000, seed: int = 0):
    """95% percentile CI of sum(num)/sum(den) resampling windows."""
    num = np.asarray(num, np.float64)
    den = np.asarray(den, np.float64)
    if len(num) < 2:
        return [float('nan'), float('nan')]
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(num), (iters, len(num)))
    vals = num[idx].sum(1) / np.maximum(den[idx].sum(1), 1)
    return [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))]


def matched_slots(budget_params: float, nonrouted: int, layers: int, unit: int) -> int:
    """Largest per-layer slot count whose resident total fits ``budget_params``."""
    return int(math.floor((budget_params - nonrouted) / (layers * unit) + 1e-9))


def model_params(meta: dict, expected: Optional[dict] = None, key: Optional[str] = None) -> Dict[str, int]:
    """Always-resident / routed params of the traced model; checks routed == L * E * unit."""
    L, E, unit = meta['num_moe_layers'], meta['num_experts'], meta['unit_params']
    total = meta.get('total_params')
    if expected is not None and key is not None:
        exp_total = expected[key]['total']
        if total is not None and total != exp_total:
            raise ValueError(f'trace total params {total} != expected_params[{key}] {exp_total}')
        total = exp_total
    if total is None:
        raise ValueError('no total params in the trace meta (pass --expected-params/--param-key)')
    routed = L * E * unit
    if meta.get('routed_params') is not None and meta['routed_params'] != routed:
        raise ValueError(f"routed params {meta['routed_params']} != L*E*unit {routed}")
    return dict(total=int(total), routed=int(routed), nonrouted=int(total - routed), unit=int(unit))


def gb(params: float) -> float:
    return params * BF16_BYTES / 1e9


# ------------------------------------------------------------------------------------------------
# simulation over a whole trace
# ------------------------------------------------------------------------------------------------
def _per_window(fn, sel, resets, *args):
    W, L = sel.shape[0], sel.shape[1]
    cnt = [np.zeros((W, L), np.int64) for _ in range(4)]
    peaks = np.zeros(W, np.int64)
    for w in range(W):
        bufs = [np.zeros(L, np.int64) for _ in range(4)]
        peaks[w] = fn(np.ascontiguousarray(sel[w]), resets[w], *args, *bufs)
        for b, c in zip(bufs, cnt):
            c[w] = b
    return cnt, peaks


def run_policy(policy: str, sel, resets, slots: int, num_experts: int, steady_from: int):
    L = sel.shape[1]
    if policy == 'lru':
        (loads, ev, st, cold), peaks = _per_window(_lru_layers, sel, resets, slots, num_experts, steady_from)
    elif policy == 'belady':
        (loads, ev, st, cold), peaks = _per_window(_belady_layers, sel, resets, slots, num_experts, steady_from)
    elif policy == 'global_lru':
        (loads, ev, st, cold), peaks = _per_window(_lru_global, sel, resets, slots * L, num_experts, steady_from)
    else:
        raise ValueError(policy)
    return dict(loads=loads, evicts=ev, steady=st, cold=cold, peak=peaks)


LES_VARIANTS = ('fk', 'om')
LES_MAX_DEPTH = 16  # LLAMA_MOE_LOOKAHEAD_PREFETCH_DEPTH upper bound (OM llama-moe-slot.cpp:121,186-194)


def les_pred(pred, K: int, no_first: bool = False) -> np.ndarray:
    """pred[..., :K] as a contiguous copy; ``no_first`` masks the first MoE layer's prediction (axis -3 =
    layer), as OM (no dense->MoE hand-off; arm() rejects target layer < 1, llama-moe-slot.cpp:353,
    2632-2633)."""
    p = np.array(pred[..., :K], np.uint8, copy=True)
    if no_first:
        p[..., 0, :, :] = NONE
    return p


def les_window(s: int, K: int, k: int):
    """Window split for a per-layer budget of ``s`` slots at depth K: c = s - K. Returns (c, clamped) or
    (None, reason). c <= 0 is the window-off mode (its own rows, see run_les_off); 1 <= c < k is clamped
    up to k as the runtime does (OM llama-model.cpp:2132-2137), so the window c + K then exceeds s."""
    c = s - K
    if c <= 0:
        return None, f'c = {c} <= 0: decode window off (reported once under les_window_off)'
    if c < k:
        return k, True
    return c, False


def run_les(sel, pred, resets, c: int, K: int, num_experts: int, steady_from: int,
            variant: str = 'fk', no_first: bool = False):
    """``variant`` fk | om selects the prefetch eviction (see _les_core); ``no_first`` masks pred[:, 0]."""
    if variant not in LES_VARIANTS:
        raise ValueError(f'unknown LES variant {variant}')
    W, L = sel.shape[0], sel.shape[1]
    names = ('crit', 'pf_loads', 'pf_useful', 'pf_wasted', 'evicts', 'steady')
    out = {n: np.zeros((W, L), np.int64) for n in names}
    peaks = np.zeros(W, np.int64)
    for w in range(W):
        bufs = [np.zeros(L, np.int64) for _ in names]
        peaks[w] = _les_core(np.ascontiguousarray(sel[w]), les_pred(pred[w], K, no_first),
                             resets[w], c, K, num_experts, steady_from, 1 if variant == 'fk' else 0, *bufs)
        for n, b in zip(names, bufs):
            out[n][w] = b
    out['peak'] = peaks
    return out


def run_les_off(sel, pred, resets, K: int, num_experts: int, stale_filter: bool = True):
    """OM window-off LES (always without a first-layer prediction); K = 0 = no-cache baseline."""
    W, L, T = sel.shape[:3]
    names = ('crit', 'pf_loads', 'pf_useful', 'pf_wasted')
    out = {n: np.zeros((W, L), np.int64) for n in names}
    for w in range(W):
        p = les_pred(pred[w], K, True) if K else np.full((L, T, 0), NONE, np.uint8)
        bufs = [np.zeros(L, np.int64) for _ in names]
        _les_off_layers(np.ascontiguousarray(sel[w]), p, resets[w], K, num_experts, 1 if stale_filter else 0,
                        *bufs)
        for n, b in zip(names, bufs):
            out[n][w] = b
    return out


def _summ(x: np.ndarray, tokens: np.ndarray) -> dict:
    """x [W, L] counts -> per-token total, per-layer per-token, 95% CI over windows."""
    tot = int(tokens.sum())
    return dict(per_token=float(x.sum() / max(tot, 1)),
                per_layer=[float(v) for v in x.sum(0) / max(tot, 1)],
                ci95=bootstrap_ci(x.sum(1), tokens))


def _les_metrics(r, ntok, nsteady=None, p=None) -> dict:
    d = dict(total_loads=_summ(r['crit'] + r['pf_loads'], ntok),
             critical_misses=_summ(r['crit'], ntok),
             prefetch_loads=_summ(r['pf_loads'], ntok),
             prefetch_useful=_summ(r['pf_useful'], ntok),
             prefetch_wasted=_summ(r['pf_wasted'], ntok))
    if nsteady is not None and 'steady' in r:
        d['steady_loads'] = _summ(r['steady'], nsteady)
    if p is not None and 'peak' in r:
        peak_exp = int(r['peak'].max())
        d.update(peak_resident_experts=peak_exp,
                 peak_resident_params=int(p['nonrouted'] + peak_exp * p['unit']),
                 peak_resident_gb_bf16=gb(p['nonrouted'] + peak_exp * p['unit']))
    return d


def les_rows(k: int, les_k: Sequence[int], variants: Sequence[str], no_first: bool, pred_width: int):
    """(name, variant, K, first_layer_pred) of the windowed LES rows at one budget.
      fk         FK semantics: prefetch eviction protects the prediction, the first MoE layer is
                 predicted from the dense block (FK hand-off); FK truncates the prediction to the decode
                 top-k (FK llama-moe-slot.cpp:2455-2462), so only K <= k.
      fk_nofirst FK without the first-layer prediction (sensitivity, M3; ``no_first``).
      om         pure OM: OM prefetch eviction AND no first-MoE-layer prediction; K <= 16.
      om_evict   OM prefetch eviction with the FK first-layer prediction (decomposition row)."""
    rows = []
    for K in les_k:
        if K < 1 or K > pred_width:
            continue
        if 'fk' in variants and K <= k:
            rows.append((f'fk_K{K}', 'fk', K, True))
            if no_first:
                rows.append((f'fk_nofirst_K{K}', 'fk', K, False))
        if 'om' in variants and K <= LES_MAX_DEPTH:
            rows.append((f'om_K{K}', 'om', K, False))
            rows.append((f'om_evict_K{K}', 'om', K, True))
    return rows


def _les_grid_point(sel, pred, resets, s, k, E, steady_from, les_k, variants, no_first, ntok, nsteady, p):
    les = {}
    for name, variant, K, first in les_rows(k, les_k, variants, no_first, pred.shape[-1]):
        c, clamped = les_window(s, K, k)
        base = dict(variant=variant, K=K, first_layer_pred=first, slots_budget=s)
        if c is None:  # not a windowed runtime config: no row (window-off rows are reported once)
            continue
        r = run_les(sel, pred, resets, c, K, E, steady_from, variant, not first)
        les[name] = dict(base, c=c, window=c + K, clamped=clamped, **_les_metrics(r, ntok, nsteady, p))
    return les


OM_OFF_ASSUMES = ('shared bank: OM shared_bank = on (slot tensors are views of one bank, '
                  'llama-moe-slot.cpp:652-659), so each layer map is cleared per step '
                  '(:2390 shared_bank && !window_mode); without it that clear does not run and the map '
                  'carries across tokens (not modelled)')


def les_window_off(sel, pred, resets, k, E, les_off_k, ntok, p) -> dict:
    """No-cache baseline and OM window-off LES rows (independent of the slot budget)."""
    L = sel.shape[1]
    r = run_les_off(sel, pred, resets, 0, E)
    out = dict(no_cache=dict(loads=_summ(r['crit'], ntok),
                             note='every requested expert read every token (no expert cache, no prefetch)'))
    if pred is None:
        return out
    for K in les_off_k:
        if K < 1 or K > min(pred.shape[-1], LES_MAX_DEPTH):
            continue
        for stale in (True, False):
            r = run_les_off(sel, pred, resets, K, E, stale)
            name = f'om_off_K{K}' if stale else f'om_off_nofilter_K{K}'
            out[name] = dict(variant='om_window_off', K=K, first_layer_pred=False, stale_filter=stale,
                             assumes=OM_OFF_ASSUMES, bank_slots_min=k + 2 * K,
                             bank_gb_bf16=gb((k + 2 * K) * p['unit']),
                             **_les_metrics(r, ntok))
    return out


def simulate(trace: dict, grid: Sequence[int] = (4, 8, 16, 32), les_k: Sequence[int] = (4, 8),
             reset: str = 'window', steady_from: int = 512, policies=('lru', 'belady', 'global_lru'),
             les_variants: Sequence[str] = LES_VARIANTS, les_no_first: bool = True,
             les_off_k: Sequence[int] = (4, 8),
             expected: Optional[dict] = None, param_key: Optional[str] = None,
             ref_nonrouted: int = REF_NONROUTED, ref_layers: int = REF_LAYERS,
             prefill_n: Sequence[int] = (512, 2048, 8192), chr_segment: int = 256) -> dict:
    meta = trace['meta']
    out: Dict = dict(meta=meta, reset=reset, steady_from=steady_from, numba=HAVE_NUMBA)
    L = int(meta['num_moe_layers'])
    if L == 0:  # dense: every parameter resident, nothing swapped
        total = meta.get('total_params') or (expected[param_key]['total'] if expected and param_key else None)
        out['dense'] = dict(loads_per_token=0.0, resident_params=total,
                            resident_gb_bf16=None if total is None else gb(total))
        return out
    sel = trace['sel']
    W, _, T, k = sel.shape
    E = int(meta['num_experts'])
    assert sel.dtype == np.uint8 and E <= NONE
    p = model_params(meta, expected, param_key)
    unit = p['unit']
    tokens_arr = trace.get('tokens')
    resets = np.stack([reset_mask(None if tokens_arr is None else tokens_arr[w], T, reset) for w in range(W)])
    ntok = np.full(W, T, np.int64)
    nsteady = np.full(W, max(T - steady_from, 0), np.int64)
    out['params'] = dict(p, active=p['nonrouted'] + L * k * unit)
    out['windows'], out['tokens_per_window'], out['num_moe_layers'], out['topk'] = W, T, L, k

    # budget-free locality
    nfe = np.zeros((W, L), np.int64)
    pairs = np.zeros(W, np.int64)
    for w in range(W):
        nfe[w], pairs[w] = nfe_window(sel[w], resets[w], E)
    out['nfe'] = dict(per_token=float(nfe.sum() / max(pairs.sum(), 1)),
                      per_layer=[float(v) for v in nfe.sum(0) / max(pairs.sum(), 1)],
                      ci95=bootstrap_ci(nfe.sum(1), pairs),
                      eor_per_layer=[float(1 - v / k) for v in nfe.sum(0) / max(pairs.sum(), 1)])
    # StickyMoE metrics: top-1 SR and LRU C=2 top-1 CHR
    sticky = {}
    for name, top1 in (('sel_slot0', sel[..., 0]), ('g_argmax', trace.get('top1_g')),
                       ('biased_argmax', trace.get('top1_b'))):
        if top1 is None:
            continue
        sw = np.zeros((W, L), np.int64)
        pr = np.zeros((W, L), np.int64)
        for w in range(W):
            sw[w], pr[w] = switch_window(top1[w], resets[w])
        d = dict(sr=float(sw.sum() / max(pr.sum(), 1)),
                 sr_per_layer=[float(v) for v in sw.sum(0) / np.maximum(pr.sum(0), 1)])
        for seg in (0, chr_segment):
            hits = np.zeros(L, np.int64)
            reqs = np.zeros(L, np.int64)
            for w in range(W):
                _top1_lru(np.ascontiguousarray(top1[w]), resets[w], 2, seg, hits, reqs)
            d[f'chr_c2_seg{seg}'] = float(hits.sum() / max(reqs.sum(), 1))
        sticky[name] = d
    out['sticky_metrics'] = sticky
    out['prefill_distinct'] = {str(n): [float(v) for v in np.mean([prefill_distinct(sel[w], n) for w in range(W)], 0)]
                               for n in prefill_n if n <= T}

    # budget grid: same per-layer slots, and matched total bytes against the 1:23 reference
    points = []
    for c_ref in grid:
        budget = ref_nonrouted + ref_layers * c_ref * unit
        points.append(dict(rule='per_layer', c_ref=c_ref, slots=int(c_ref)))
        points.append(dict(rule='matched_bytes', c_ref=c_ref, budget_params=int(budget),
                           budget_gb_bf16=gb(budget),
                           slots=matched_slots(budget, p['nonrouted'], L, unit)))
    cache: Dict = {}
    results = []
    for pt in points:
        s = pt['slots']
        if s < k:
            results.append(dict(pt, skipped=f'slots {s} < topk {k}'))
            continue
        if s not in cache:
            res = {}
            for pol in policies:
                r = run_policy(pol, sel, resets, s, E, steady_from)
                peak_exp = int(r['peak'].max())
                res[pol] = dict(
                    loads=_summ(r['loads'], ntok),
                    loads_mb_per_token=float(r['loads'].sum() / ntok.sum() * unit * BF16_BYTES / 1e6),
                    replacements=_summ(r['evicts'], ntok),
                    cold_fills=_summ(r['cold'], ntok),
                    steady_loads=_summ(r['steady'], nsteady),
                    peak_resident_experts=peak_exp,
                    peak_resident_params=int(p['nonrouted'] + peak_exp * unit),
                    peak_resident_gb_bf16=gb(p['nonrouted'] + peak_exp * unit),
                )
            if 'pred' in trace and trace['pred'] is not None:
                res['les'] = _les_grid_point(sel, trace['pred'], resets, s, k, E, steady_from, les_k,
                                             les_variants, les_no_first, ntok, nsteady, p)
            cache[s] = res
        results.append(dict(pt, **cache[s]))
    out['grid'] = results
    pred = trace.get('pred')
    out['les_window_off'] = les_window_off(sel, pred if 'om' in les_variants else None, resets, k, E,
                                           les_off_k, ntok, p)
    if pred is not None:  # no LES rows without a prediction: no semantics block either
        out['les_semantics'] = dict(
            variants=list(les_variants),
            fk='tc-mb/llama.cpp-omni@410b7f1: prefetch eviction protects the prediction; first MoE layer '
               'predicted from the dense block; K <= top-k',
            om='OpenBMB/llama.cpp-omni@a64932e: prefetch eviction = oldest slot not claimed by this batch; '
               'no first-MoE-layer prediction; K <= 16',
            window='c = slots - K; c <= 0 -> decode window off (les_window_off); 1 <= c < top-k clamped to top-k',
            overlap='ideal: every prefetch lands before its layer (timing: les_latency.py)')
    return out


def lory_accounting(nonrouted: int, layers: int = 23, experts: int = 16, expert_units: int = 4,
                    segment: int = 256, unit: int = UNIT_768, spare_slots: int = 0) -> dict:
    """Analytic Lory rows (no trace: LoryRouter is not a TopKRouter). (A) all experts resident, 0
    loads. (B) streamed merge: one merged expert (expert_units) resident per layer plus a streaming
    buffer of one expert; every segment reads all experts of every layer: LRU gets no hit on the
    cyclic sweep, Belady with ``spare_slots`` raw experts per layer saves spare/experts of it."""
    full = nonrouted + layers * experts * expert_units * unit
    sweep = layers * experts * expert_units / segment
    return dict(
        A=dict(resident_params=full, resident_gb_bf16=gb(full), loads_per_token=0.0),
        B=dict(resident_params=nonrouted + layers * expert_units * unit + expert_units * unit,
               loads_per_token_lru=sweep,
               loads_per_token_belady=sweep * (experts - spare_slots) / experts),
    )


def load_trace(path: str) -> dict:
    z = np.load(path, allow_pickle=False)
    tr = {k: z[k] for k in z.files if k != 'meta'}
    tr['meta'] = json.loads(str(z['meta']))
    return tr


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('trace')
    ap.add_argument('--out', default=None)
    ap.add_argument('--grid', default='4,8,16,32')
    ap.add_argument('--les-k', default='4,8')
    ap.add_argument('--reset', default='window', choices=['window', 'bos'])
    ap.add_argument('--steady-from', type=int, default=512)
    ap.add_argument('--policies', default='lru,belady,global_lru')
    ap.add_argument('--expected-params', default=None)
    ap.add_argument('--param-key', default=None)
    ap.add_argument('--windows', type=int, default=0, help='use only the first N windows (0 = all)')
    ap.add_argument('--les-variant', default='both', choices=['fk', 'om', 'both'],
                    help='LES semantics: fk (tc-mb fork), om (OpenBMB release) or both (default)')
    ap.add_argument('--les-no-first', type=int, default=1, choices=[0, 1],
                    help='1: add the FK "no first-layer prediction" sensitivity row (default 1)')
    ap.add_argument('--les-off-k', default='4,8', help='OM window-off depths ("" = none)')
    a = ap.parse_args(argv)
    tr = load_trace(a.trace)
    if a.windows:
        for key in ('sel', 'pred', 'top1_g', 'top1_b', 'tokens'):
            if key in tr:
                tr[key] = tr[key][: a.windows]
    expected = None
    if a.expected_params:
        with open(a.expected_params) as f:
            expected = json.load(f)
    res = simulate(tr, grid=[int(x) for x in a.grid.split(',') if x],
                   les_k=[int(x) for x in a.les_k.split(',') if x], reset=a.reset,
                   steady_from=a.steady_from, policies=tuple(a.policies.split(',')),
                   expected=expected, param_key=a.param_key,
                   les_variants=LES_VARIANTS if a.les_variant == 'both' else (a.les_variant,),
                   les_no_first=bool(a.les_no_first),
                   les_off_k=[int(x) for x in a.les_off_k.split(',') if x])
    out = a.out or os.path.splitext(a.trace)[0] + f'.sim_{a.reset}.json'
    with open(out + '.tmp', 'w') as f:
        json.dump(res, f, indent=1)
    os.replace(out + '.tmp', out)
    print(f'[cache_sim] {out} (numba={HAVE_NUMBA})', file=sys.stderr)
    for r in res.get('grid', []):
        if 'lru' in r:
            print(f"  {r['rule']:<13s} c_ref={r['c_ref']:<3d} slots={r['slots']:<3d} "
                  f"LRU {r['lru']['loads']['per_token']:.3f} u/tok  Belady "
                  f"{r['belady']['loads']['per_token'] if 'belady' in r else float('nan'):.3f}  "
                  f"peak {r['lru']['peak_resident_gb_bf16']:.3f} GB", file=sys.stderr)
            for name, d in r.get('les', {}).items():
                if 'critical_misses' in d:
                    print(f"    LES {name:<16s} c+K={d['c']}+{d['K']}{' (clamped)' if d['clamped'] else ''}  "
                          f"total {d['total_loads']['per_token']:.3f}  critical "
                          f"{d['critical_misses']['per_token']:.3f} u/tok", file=sys.stderr)
    for name, d in res.get('les_window_off', {}).items():
        v = d['loads'] if name == 'no_cache' else d['critical_misses']
        print(f"  {name:<20s} {'loads' if name == 'no_cache' else 'critical'} {v['per_token']:.3f} u/tok",
              file=sys.stderr)
    return res


if __name__ == '__main__':
    main()
