#!/usr/bin/env python3
"""Oracle-MoE (simplified, variant B) oracle-space fit: collected a_t rows -> per-layer mean, SVD
projection and spherical K-means centroids (docs/plans/2026-12-25-oracle-moe-design.md §2.2 (b)).

  oracle_fit.py --collect <prefix> --out <oracle_space.pt> [--rank 64] [--k 64] [--n-init 3]
                [--max-iter 100] [--seed 1234] [--device cpu|cuda] [--scale 4.0]

Input: ``<prefix>.rank*.pt`` written by the a_t collector (``--moe-oracle-collect <prefix>``,
megatron/core/transformer/moe/oracle_router.py ``OracleCollector``): ``{'layers': {i: [n, D] bf16},
...}`` with ``i`` the 0-based ``decoder.layers.<i>`` index. All rank files must hold the same layers.

Per layer (rows of all ranks concatenated, fp32 -> fp64 for the statistics):

1. ``mean = mean(X)``; ``Xc = X - mean``.
2. ``proj`` = top-``rank`` eigenvectors of ``Xc^T Xc / N`` (= right singular vectors of ``Xc``),
   ``[D, rank]``, columns in decreasing variance; the sign of each column is fixed so that its
   largest-magnitude entry is positive (deterministic output).
3. ``Z = normalize(Xc @ proj)`` (unit rows; a row with zero projection stays 0 and is never the
   nearest point of a centre).
4. Spherical K-means, ``k`` centres: k-means++ seeding on cosine distance ``1 - cos``, Lloyd steps
   (assign = argmax cos, centre = normalized member sum) until no assignment changes or
   ``max_iter``; an empty cluster is re-seeded with the point farthest from its centre.
   ``n_init`` restarts (seeds ``seed + 1000 * restart``); the one with the smallest inertia
   ``sum(1 - max cos)`` is kept.

Output ``oracle_space.pt``::

    {'version': 1, 'rank': r, 'k': k, 'scale': s, 'seed': ..., 'source': <prefix>,
     'layers': {i: {'mean': [D] fp32, 'proj': [D, r] fp32, 'centroids': [k, r] fp32 unit rows}},
     'stats': {i: {'rows', 'explained_var', 'inertia', 'cluster_sizes', 'max_over_mean',
                   'empty_reseeds', 'iters'}}}

``oracle_init.py`` puts ``layers`` into the checkpoint as the router buffers ``oracle_mean`` /
``oracle_proj`` / ``oracle_centroids``. Standalone (torch only); GPU if ``--device cuda``.
"""
import argparse
import glob
import json
import math
import os
import sys
import time

import torch


# ------------------------------------------------------------------------------------------------
# Pure functions (tested on CPU)
# ------------------------------------------------------------------------------------------------
def pca(x, rank):
    """(mean [D], proj [D, rank], explained variance ratio of the kept axes) of rows ``x`` [N, D]."""
    x = x.double()
    mean = x.mean(0)
    xc = x - mean
    cov = (xc.t() @ xc) / x.shape[0]
    evals, evecs = torch.linalg.eigh(cov)  # ascending
    order = torch.argsort(evals, descending=True)
    evals, evecs = evals[order].clamp_min(0), evecs[:, order]
    proj = evecs[:, :rank]
    # deterministic sign: largest-|.| entry of every column positive
    idx = proj.abs().argmax(0)
    sign = torch.sign(proj[idx, torch.arange(proj.shape[1])])
    sign[sign == 0] = 1
    proj = proj * sign
    total = evals.sum()
    ratio = (evals[:rank].sum() / total).item() if total > 0 else 0.0
    return mean, proj, ratio


def project(x, mean, proj):
    """Unit rows ``normalize((x - mean) @ proj)`` (fp32)."""
    z = (x.double() - mean.double()) @ proj.double()
    return torch.nn.functional.normalize(z, dim=-1, eps=1e-12).float()


def _kmeanspp(z, k, gen):
    """Greedy k-means++ (as scikit-learn): each step draws 2 + log(k) candidates ~ D(x) and keeps
    the one that lowers the total cosine distance the most."""
    n = z.shape[0]
    trials = 2 + int(math.log(k))
    first = torch.randint(n, (1,), generator=gen).item()
    centres = [z[first]]
    d = (1 - z @ z[first]).clamp_min(0)
    for _ in range(1, k):
        w = d.double().cpu()
        if w.sum() <= 0:
            cand = torch.randint(n, (trials,), generator=gen)
        else:
            cand = torch.multinomial(w, trials, replacement=True, generator=gen)
        dc = torch.minimum(d[None], (1 - z[cand.to(z.device)] @ z.t()).clamp_min(0))  # [trials, n]
        best = dc.sum(1).argmin().item()
        centres.append(z[cand[best].item()])
        d = dc[best]
    return torch.stack(centres)


def spherical_kmeans(z, k, n_init=3, max_iter=100, seed=1234):
    """Best-of-``n_init`` spherical K-means on unit rows ``z`` [N, r].

    Returns (centroids [k, r] unit rows, labels [N], info dict)."""
    if z.shape[0] < k:
        raise ValueError(f'{z.shape[0]} rows < k = {k}')
    best = None
    for restart in range(n_init):
        gen = torch.Generator().manual_seed(seed + 1000 * restart)
        c = _kmeanspp(z, k, gen)
        labels = None
        reseeds = 0
        it = 0
        for it in range(1, max_iter + 1):
            sim = z @ c.t()
            new = sim.argmax(1)
            if labels is not None and torch.equal(new, labels):
                break
            labels = new
            sums = torch.zeros_like(c).index_add_(0, labels, z)
            counts = torch.bincount(labels, minlength=k)
            empty = (counts == 0).nonzero().flatten().tolist()
            if empty:
                far = (1 - sim.max(1).values)
                for e in empty:  # farthest point from its centre becomes the new centre
                    j = far.argmax().item()
                    sums[e] = z[j]
                    far[j] = -1
                    reseeds += 1
            c = torch.nn.functional.normalize(sums, dim=-1, eps=1e-12)
        sim = z @ c.t()
        labels = sim.argmax(1)
        inertia = (1 - sim.max(1).values).sum().item()
        if best is None or inertia < best[2]['inertia']:
            best = (c, labels, {'inertia': inertia, 'iters': it, 'empty_reseeds': reseeds,
                                'restart': restart})
    return best


def fit_layer(x, rank, k, n_init=3, max_iter=100, seed=1234, device='cpu'):
    """Full per-layer fit of rows ``x`` [N, D]: returns (space dict, stats dict)."""
    x = x.to(device)
    mean, proj, ratio = pca(x, rank)
    z = project(x, mean, proj)
    c, labels, info = spherical_kmeans(z, k, n_init=n_init, max_iter=max_iter, seed=seed)
    sizes = torch.bincount(labels, minlength=k).cpu()
    space = {'mean': mean.float().cpu(), 'proj': proj.float().cpu(), 'centroids': c.float().cpu()}
    stats = {'rows': int(x.shape[0]), 'explained_var': ratio, 'inertia': info['inertia'],
             'cluster_sizes': sizes.tolist(), 'max_over_mean': (sizes.max() / sizes.float().mean()).item(),
             'empty_reseeds': info['empty_reseeds'], 'iters': info['iters'], 'restart': info['restart']}
    return space, stats


# ------------------------------------------------------------------------------------------------
# Files
# ------------------------------------------------------------------------------------------------
def load_collect(prefix):
    """{layer index: [N, D] rows of all ranks (rank order)} and the list of files."""
    files = sorted(glob.glob(f'{prefix}.rank*.pt'))
    if not files:
        raise FileNotFoundError(f'no {prefix}.rank*.pt')
    per_layer = {}
    layer_sets = []
    for f in files:
        d = torch.load(f, map_location='cpu', weights_only=False)
        layer_sets.append(sorted(d['layers']))
        for i, x in d['layers'].items():
            per_layer.setdefault(i, []).append(x)
    if any(s != layer_sets[0] for s in layer_sets):
        raise ValueError(f'rank files disagree on the layers: {layer_sets}')
    return {i: torch.cat(v) for i, v in sorted(per_layer.items())}, files


def fit(prefix, out, rank=64, k=64, n_init=3, max_iter=100, seed=1234, device='cpu', scale=4.0):
    rows, files = load_collect(prefix)
    print(f'[oracle_fit] {len(files)} rank files, layers {list(rows)}', flush=True)
    layers, stats = {}, {}
    for i, x in rows.items():
        t0 = time.time()
        if torch.isnan(x.float()).any():
            raise ValueError(f'layer {i}: NaN in the collected rows')
        layers[i], stats[i] = fit_layer(x.float(), rank, k, n_init, max_iter, seed + i, device)
        s = stats[i]
        print(f'[oracle_fit] layer {i}: rows {s["rows"]}, explained var {s["explained_var"]:.3f}, '
              f'inertia/row {s["inertia"] / s["rows"]:.4f}, clusters max/mean {s["max_over_mean"]:.2f} '
              f'min {min(s["cluster_sizes"])}, reseeds {s["empty_reseeds"]}, iters {s["iters"]} '
              f'({time.time() - t0:.1f}s)', flush=True)
    obj = {'version': 1, 'rank': rank, 'k': k, 'scale': scale, 'seed': seed, 'source': prefix,
           'layers': layers, 'stats': stats}
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    torch.save(obj, out + '.tmp')
    os.replace(out + '.tmp', out)
    with open(out + '.stats.json', 'w') as f:
        json.dump({str(i): s for i, s in stats.items()}, f, indent=1)
    print(f'[oracle_fit] wrote {out}', flush=True)
    return obj


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--collect', required=True, help='collector prefix (<prefix>.rank*.pt)')
    ap.add_argument('--out', required=True)
    ap.add_argument('--rank', type=int, default=64)
    ap.add_argument('--k', type=int, default=64, help='number of centres = number of experts')
    ap.add_argument('--n-init', type=int, default=3)
    ap.add_argument('--max-iter', type=int, default=100)
    ap.add_argument('--seed', type=int, default=1234)
    ap.add_argument('--scale', type=float, default=4.0, help='recorded only (the router uses --moe-oracle-scale)')
    ap.add_argument('--device', default='cpu')
    a = ap.parse_args(argv)
    if a.device == 'cuda' and not torch.cuda.is_available():
        a.device = 'cpu'
    fit(a.collect, a.out, a.rank, a.k, a.n_init, a.max_iter, a.seed, a.device, a.scale)
    return 0


if __name__ == '__main__':
    sys.exit(main())
