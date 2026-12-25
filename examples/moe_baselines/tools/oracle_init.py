#!/usr/bin/env python3
"""Oracle-MoE variant B init: warm-up token-MoE checkpoint -> oracle_b checkpoint (torch_dist).

  oracle_init.py --src <warmup ckpt dir> --dst <oracle_b ckpt dir> --space <oracle_space.pt>
                 [--expect-iteration 2384] [--force]

Reads the iteration ``<src>/latest_checkpointed_iteration.txt`` points at and writes
``<dst>/iter_XXXXXXX`` with the same iteration (layout like ``lory_upcycle.py``):

* every key of a MoE router is dropped: the gate ``decoder.layers.<i>.mlp.router.weight``, its
  optimizer states (``[chained_<j>.]optimizer.state.<name>.decoder.layers.<i>.mlp.router.weight``:
  MuonH fp32 copy and momentum), and the Quantile-Balancing buffers ``expert_bias`` /
  ``qb_bin_bounds`` (also their ``logit_`` variants). Variant B has no gate and no balancing.
* ``decoder.layers.<i>.mlp.router.oracle_mean`` [D], ``oracle_proj`` [D, r], ``oracle_centroids``
  [E, r] (fp32) are added from ``oracle_space.pt`` (``oracle_fit.py``) for exactly the layers that
  had a router (the space must cover the same set of layers, with E = the gate's row count).
* everything else (attention, experts, shared experts, embeddings, norms, their optimizer states,
  the Adam distributed-optimizer buckets (embeddings/norms only; the router is a MuonH matrix),
  RNG state, ``common_state`` with iteration / scheduler / optimizer param groups (MuonH groups
  carry no parameter lists; states are keyed by parameter name), train state, tokenizer) is
  copied unchanged: the run resumes at the next iteration on the same LR schedule and data order.

Idempotent and safe to interrupt (temporary directory -> rename, trackers last). Does nothing when
``<dst>`` already has a tracker at the source iteration (unless ``--force``) and refuses, force or
not, to write into a ``<dst>`` holding a later iteration (a started run is never rewound).
Standalone (torch only); CPU; prints its peak RSS at the end.
"""
import argparse
import importlib.util
import os
import re
import shutil
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
_spec = importlib.util.spec_from_file_location('lory_upcycle', os.path.join(HERE, 'lory_upcycle.py'))
_lu = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_lu)
read_dcp, write_dcp = _lu.read_dcp, _lu.write_dcp
read_tracker, iter_dir, later_iterations = _lu.read_tracker, _lu.iter_dir, _lu.later_iterations
TRACKER, TRAIN_STATE_TRACKER, peak_rss_gb = _lu.TRACKER, _lu.TRAIN_STATE_TRACKER, _lu.peak_rss_gb

ROUTER_KEY_RE = re.compile(r'^(?:(?:chained_\d+\.)?optimizer\.state\.([^.]+)\.)?decoder\.layers\.(\d+)\.mlp\.router\.(.+)$')
DROP_BUFFERS = {'expert_bias', 'qb_bin_bounds', 'logit_expert_bias', 'logit_qb_bin_bounds'}
ORACLE_BUFFERS = ('oracle_mean', 'oracle_proj', 'oracle_centroids')


def classify(key):
    """None for a non-router key, else (kind, layer index): kind in
    'gate' | 'gate_state' | 'qb_buffer' | 'oracle_buffer'. Unknown router keys raise."""
    m = ROUTER_KEY_RE.match(key)
    if not m:
        if '.mlp.router.' in key:
            raise ValueError(f'{key}: router key the init does not know how to treat')
        return None
    state, layer, name = m.group(1), int(m.group(2)), m.group(3)
    if name == 'weight':
        return ('gate_state' if state else 'gate'), layer
    if state:
        raise ValueError(f'{key}: optimizer state of a router tensor other than the gate')
    if name in DROP_BUFFERS:
        return 'qb_buffer', layer
    if name in ORACLE_BUFFERS:
        return 'oracle_buffer', layer
    raise ValueError(f'{key}: router key the init does not know how to treat')


def init_state_dict(sd, space):
    """Return (new flat state dict, counts). ``space`` is the loaded ``oracle_space.pt``."""
    out, counts = {}, {'gate': 0, 'gate_state': 0, 'qb_buffer': 0, 'other': 0}
    gate_layers = {}
    for key in sorted(sd):
        c = classify(key)
        if c is None:
            out[key] = sd[key]
            counts['other'] += 1
            continue
        kind, layer = c
        if kind == 'oracle_buffer':
            raise ValueError(f'{key}: the source already has oracle buffers (not a token-MoE warm-up)')
        counts[kind] += 1
        if kind == 'gate':
            gate_layers[layer] = tuple(sd[key].shape)
    if not gate_layers:
        raise ValueError('no router gate found in the source checkpoint')
    layers = {int(i): v for i, v in space['layers'].items()}
    if set(layers) != set(gate_layers):
        raise ValueError(f'oracle space layers {sorted(layers)} != source router layers {sorted(gate_layers)}')
    r = int(space['rank'])
    for i, (E, _H) in sorted(gate_layers.items()):
        L = layers[i]
        mean, proj, cent = L['mean'].float(), L['proj'].float(), L['centroids'].float()
        D = mean.shape[0]
        if proj.shape != (D, r) or cent.shape != (E, r):
            raise ValueError(f'layer {i}: proj {tuple(proj.shape)} / centroids {tuple(cent.shape)}, '
                             f'expected ({D}, {r}) / ({E}, {r})')
        if not torch.allclose(cent.norm(dim=-1), torch.ones(E), atol=1e-4):
            raise ValueError(f'layer {i}: centroids are not unit rows')
        if not (torch.isfinite(mean).all() and torch.isfinite(proj).all() and torch.isfinite(cent).all()):
            raise ValueError(f'layer {i}: non-finite oracle space')
        p = f'decoder.layers.{i}.mlp.router.'
        out[p + 'oracle_mean'] = mean.contiguous()
        out[p + 'oracle_proj'] = proj.contiguous()
        out[p + 'oracle_centroids'] = cent.contiguous()
    counts['oracle_buffer'] = 3 * len(gate_layers)
    return out, counts


def init(src, dst, space_path, expect_iteration=None, force=False):
    """Write the oracle_b checkpoint. Returns the iteration, or None if ``dst`` was already done."""
    iteration = read_tracker(src)
    later = later_iterations(dst, iteration)
    if later:
        raise RuntimeError(f'{dst} already holds iterations after the warm-up ({iteration}): {later}. '
                           f'The oracle_b run has its own checkpoints; nothing written.')
    if os.path.exists(os.path.join(dst, TRACKER)) and not force:
        print(f'[oracle_init] {dst} already has {TRACKER} ({read_tracker(dst)}): nothing to do', flush=True)
        return None
    if expect_iteration is not None and iteration != expect_iteration:
        raise ValueError(f'{src}: tracker says iteration {iteration}, expected {expect_iteration}')
    src_iter = iter_dir(src, iteration)
    if not os.path.isdir(src_iter):
        raise FileNotFoundError(f'{src_iter}: the tracker points here but the directory is not on local disk')
    space = torch.load(space_path, map_location='cpu', weights_only=False)
    print(f'[oracle_init] reading {src_iter}', flush=True)
    sd = read_dcp(src_iter)
    new_sd, counts = init_state_dict(sd, space)
    del sd
    print(f'[oracle_init] keys: {counts}', flush=True)
    os.makedirs(dst, exist_ok=True)
    final = iter_dir(dst, iteration)
    tmp = final + '.oracle_tmp'
    shutil.rmtree(tmp, ignore_errors=True)
    os.makedirs(tmp)
    write_dcp(new_sd, tmp)
    del new_sd
    for name in sorted(os.listdir(src_iter)):
        p = os.path.join(src_iter, name)
        if name.endswith('.distcp') or name == '.metadata':
            continue
        if os.path.isdir(p):
            shutil.copytree(p, os.path.join(tmp, name), symlinks=True)
        else:
            shutil.copy2(p, os.path.join(tmp, name))
    shutil.copy2(space_path, os.path.join(tmp, 'oracle_space.pt'))  # provenance
    if os.path.exists(final):
        shutil.rmtree(final)
    os.rename(tmp, final)
    if os.path.exists(os.path.join(src, TRAIN_STATE_TRACKER)):
        shutil.copy2(os.path.join(src, TRAIN_STATE_TRACKER), os.path.join(dst, TRAIN_STATE_TRACKER))
    with open(os.path.join(dst, TRACKER + '.tmp'), 'w') as f:
        f.write(str(iteration))
    os.replace(os.path.join(dst, TRACKER + '.tmp'), os.path.join(dst, TRACKER))
    print(f'[oracle_init] wrote {final} (iteration {iteration})', flush=True)
    return iteration


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--src', required=True, help='warm-up checkpoint directory (oracle_warmup)')
    ap.add_argument('--dst', required=True, help='oracle_b checkpoint directory')
    ap.add_argument('--space', required=True, help='oracle_space.pt from oracle_fit.py')
    ap.add_argument('--expect-iteration', type=int, default=None)
    ap.add_argument('--force', action='store_true')
    a = ap.parse_args(argv)
    try:
        init(a.src, a.dst, a.space, a.expect_iteration, a.force)
    finally:
        print(f'[oracle_init] peak RSS {peak_rss_gb():.1f} GiB', flush=True)
    return 0


if __name__ == '__main__':
    sys.exit(main())
