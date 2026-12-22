#!/usr/bin/env python3
"""Check, from the dataset index cache only (CPU, read-only), that a run started with
--train-data-skip-samples SKIP reads samples the earlier run did not (ReMoE fine-tune after token_qb).

The earlier run (token_qb) built a BlendedDataset of size >= PRE samples and consumed blended
indices [0, PRE). The fine-tune builds the same blend (same data list, seed, sequence length) for
SKIP + FT samples and reads [SKIP, SKIP + FT). This tool finds both BlendedDataset index files in
the cache (same component list and weights; the smallest blend with size >= PRE, and the smallest
other blend with size >= SKIP + FT) and checks:

  1. prefix: the fine-tune blend's first len(pre) entries (dataset_index, dataset_sample_index)
     equal the earlier blend's — the blending order did not move;
  2. disjoint: for every component, the smallest per-component sample ordinal the fine-tune reads
     is larger than the largest one the earlier run read (ordinals count up per component, so
     with SKIP >= PRE every fine-tune sample is a later sample of the same shuffled epoch);
  3. components: each component GPTDataset's document/sample/shuffle index of the fine-tune build
     is byte-identical to the earlier build's (single epoch: the order does not depend on the
     requested size).

    python3 tools/check_data_skip.py [--cache DIR] [--pre 12207104] [--skip 12207104] [--ft 16000]
        [--path-prefix /opt/dlami/nvme/.../sim/]

Exit 0 = all checks pass, 1 = a check failed, 2 = the fine-tune blend is not in the cache yet
(run this after the fine-tune job has built its dataset indexes).
"""
import argparse
import glob
import json
import os
import sys

import numpy as np

DEFAULT_CACHE = "/groups/AI-LMM/users/taehwak.kwon/research/runs/cache"
DEFAULT_PREFIX = "/opt/dlami/nvme/"


def _load_blends(cache, path_prefix):
    blends = []
    for desc in glob.glob(os.path.join(cache, "*-BlendedDataset-train-description.txt")):
        h = os.path.basename(desc).split("-")[0]
        d = json.load(open(desc))
        comps = d.get("datasets") or []
        if not comps or not all(
            isinstance(c, dict) and c.get("dataset_path", "").startswith(path_prefix) for c in comps
        ):
            continue
        key = (tuple(c["dataset_path"] for c in comps), tuple(d["weights"]))
        blends.append(dict(hash=h, size=d["size"], key=key, comps=comps))
    return blends


def _gpt_index(cache):
    """(dataset_path, num_samples, random_seed, sequence_length) -> cache hash."""
    out = {}
    for desc in glob.glob(os.path.join(cache, "*-GPTDataset-train-description.txt")):
        d = json.load(open(desc))
        k = (d["dataset_path"], d["num_samples"], d["random_seed"], d["sequence_length"])
        out[k] = os.path.basename(desc).split("-")[0]
    return out


def _arr(cache, h, cls, name):
    return np.load(os.path.join(cache, f"{h}-{cls}-train-{name}.npy"), mmap_mode="r")


def check(cache, pre, skip, ft, path_prefix, log=print):
    blends = _load_blends(cache, path_prefix)
    pre_c = sorted((b for b in blends if b["size"] >= pre), key=lambda b: b["size"])
    if not pre_c:
        log(f"[check-data-skip] no blend of size >= {pre} under {path_prefix} in {cache}")
        return 1
    p = pre_c[0]
    ft_c = sorted(
        (b for b in blends if b["key"] == p["key"] and b["size"] >= skip + ft and b["hash"] != p["hash"]),
        key=lambda b: b["size"],
    )
    if not ft_c:
        log(f"[check-data-skip] earlier blend {p['hash']} (size {p['size']}); no fine-tune blend of "
            f"size >= {skip + ft} with the same components yet")
        return 2
    f = ft_c[0]
    log(f"[check-data-skip] earlier blend {p['hash']} size {p['size']}, fine-tune blend {f['hash']} "
        f"size {f['size']}, {len(p['comps'])} components")
    ok = True
    pdi, pds = _arr(cache, p["hash"], "BlendedDataset", "dataset_index"), _arr(
        cache, p["hash"], "BlendedDataset", "dataset_sample_index")
    fdi, fds = _arr(cache, f["hash"], "BlendedDataset", "dataset_index"), _arr(
        cache, f["hash"], "BlendedDataset", "dataset_sample_index")
    n = len(pdi)
    if np.array_equal(fdi[:n], pdi) and np.array_equal(fds[:n], pds):
        log(f"  1. prefix: the first {n} blend entries are identical  OK")
    else:
        log("  1. prefix: blend order differs  FAIL"); ok = False

    ncomp = len(p["comps"])
    used = np.asarray(pdi[:pre])
    max_pre = np.full(ncomp, -1, dtype=np.int64)
    np.maximum.at(max_pre, used, np.asarray(pds[:pre]))
    rng = slice(skip, skip + ft)
    fd, fo = np.asarray(fdi[rng]), np.asarray(fds[rng])
    min_ft = np.full(ncomp, np.iinfo(np.int64).max, dtype=np.int64)
    np.minimum.at(min_ft, fd, fo)
    touched = np.unique(fd)
    gap = int((min_ft[touched] - max_pre[touched]).min())
    if skip >= pre and gap >= 1:
        log(f"  2. disjoint: {ft} fine-tune samples from {len(touched)} components, min per-component "
            f"ordinal gap {gap}  OK")
    else:
        log(f"  2. disjoint: skip {skip} < pre {pre} or ordinal gap {gap} < 1  FAIL"); ok = False

    idx = _gpt_index(cache)
    bad = []
    for cp, cf in zip(p["comps"], f["comps"]):
        kp = (cp["dataset_path"], cp["num_samples"], cp["random_seed"], cp["sequence_length"])
        kf = (cf["dataset_path"], cf["num_samples"], cf["random_seed"], cf["sequence_length"])
        if kp not in idx or kf not in idx:
            bad.append((cp["dataset_path"], "index files missing")); continue
        for name in ("document_index", "sample_index", "shuffle_index"):
            if not np.array_equal(_arr(cache, idx[kp], "GPTDataset", name),
                                  _arr(cache, idx[kf], "GPTDataset", name)):
                bad.append((cp["dataset_path"], name))
    if bad:
        log(f"  3. components: {len(bad)} differ, e.g. {bad[:3]}  FAIL"); ok = False
    else:
        log(f"  3. components: all {ncomp} GPTDataset document/sample/shuffle indexes identical  OK")
    return 0 if ok else 1


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--cache", default=DEFAULT_CACHE)
    ap.add_argument("--pre", type=int, default=47684 * 256, help="samples the earlier run consumed")
    ap.add_argument("--skip", type=int, default=None, help="--train-data-skip-samples (default --pre)")
    ap.add_argument("--ft", type=int, default=2000 * 8, help="samples the fine-tune reads")
    ap.add_argument("--path-prefix", default=DEFAULT_PREFIX)
    a = ap.parse_args(argv)
    return check(a.cache, a.pre, a.pre if a.skip is None else a.skip, a.ft, a.path_prefix)


if __name__ == "__main__":
    sys.exit(main())
