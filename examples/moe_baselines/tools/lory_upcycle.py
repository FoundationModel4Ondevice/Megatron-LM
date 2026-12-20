#!/usr/bin/env python3
"""Lory upcycle (E2): warmup checkpoint (1 expert) -> Lory checkpoint (E experts), torch_dist format.

  lory_upcycle.py --src <warmup ckpt dir> --dst <lory ckpt dir> [--num-experts 16] [--expect-iteration 2384]
                  [--seed 1234] [--router-std <std>]

Reads the iteration that ``<src>/latest_checkpointed_iteration.txt`` points at and writes
``<dst>/iter_XXXXXXX`` with the same iteration:

* every tensor whose key ends in ``mlp.experts.linear_fc1.weight`` / ``mlp.experts.linear_fc2.weight``
  -- the bf16 model weight *and* every optimizer state of it (``[chained_<i>.]optimizer.state.<name>.<key>``:
  fp32 main copy, MuonH momentum, ...) -- is tiled ``E`` times along dim 0. ``LoryExperts`` stacks
  the experts along dim 0 (``[E*2F, H]`` and ``[E*H, F]``), so every expert becomes an exact copy
  of the warmup expert, and so does its optimizer state ("carry"; see below);
* the router (key ending in ``mlp.router.weight``, ``[1, H]`` in the warmup) becomes ``[E, H]``,
  freshly initialized ``N(0, router_std)`` (default ``1/sqrt(H)``: the presets' fan-in init, the
  same as ``LoryRouter``). Its fp32 main copy (``…optimizer.state.fp32_param.*``) gets the same
  values in fp32; its other optimizer states (momentum / Adam moments) start at zero;
* everything else (attention, norms, embeddings, shared experts, their optimizer states, RNG
  state, ``common_state`` with the iteration, scheduler and optimizer param groups, the Adam
  distributed-optimizer buckets (embeddings/norms only), train state, tokenizer) is
  copied unchanged.

With identical experts the merge ``sum_e p_e W_e = W`` for any router output, so the Lory model
computes exactly the warmup model's function at the switch (``tests/test_lory_upcycle.py``; the
1e-3 loss check is in the GPU smoke).

Optimizer state: carried. Megatron's torch_dist checkpoint stores every per-parameter optimizer
state as a model-space tensor of the parameter's own shape (``make_sharded_optimizer_tensor``;
MuonH keeps its radii out of the state for that reason and re-derives them from the weights), so
the expert states can be tiled like the weights. The iteration, LR scheduler, consumed samples
and data position are in ``common_state`` / ``train_state.pt`` and are copied as they are: Lory
resumes at the next iteration on the same schedule and data order.

Idempotent and safe to interrupt: the new iteration directory is written under a temporary name
and renamed; the trackers (``latest_checkpointed_iteration.txt`` and ``latest_train_state.pt``)
are written last. If ``<dst>`` already has a tracker the tool does nothing (exit 0) unless
``--force``. It refuses, ``--force`` or not, to write into a ``<dst>`` that holds a tracker or an
``iter_*`` after the source iteration (a Lory run with its own checkpoints is never rewound).
Standalone (torch only); runs on CPU in the training container; prints its peak RSS at the end.
"""
import argparse
import io
import math
import os
import re
import shutil
import sys

import torch
from torch.distributed.checkpoint import FileSystemReader, FileSystemWriter
from torch.distributed.checkpoint import load as dcp_load
from torch.distributed.checkpoint import save as dcp_save
from torch.distributed.checkpoint.default_planner import DefaultLoadPlanner, DefaultSavePlanner
from torch.distributed.checkpoint.metadata import BytesStorageMetadata, TensorStorageMetadata
from torch.distributed.checkpoint.planner import WriteItemType

TRACKER = 'latest_checkpointed_iteration.txt'
TRAIN_STATE_TRACKER = 'latest_train_state.pt'
EXPERT_RE = re.compile(r'(^|\.)mlp\.experts\.linear_fc[12]\.weight$')
ROUTER_RE = re.compile(r'(^|\.)mlp\.router\.weight$')
# Optimizer state of a parameter: ``[chained_<i>.]optimizer.state.<name>.<model key>`` (the MuonH/Adam
# chained optimizer prefixes ``chained_<i>.``; seen in a real warmup checkpoint, E2 smoke).
OPT_STATE_RE = re.compile(r'^(?:chained_\d+\.)?optimizer\.state\.([^.]+)\.(.*)$')


# ------------------------------------------------------------------------------------------------
# Pure transform (tested on CPU)
# ------------------------------------------------------------------------------------------------
def classify(key):
    """'expert' | 'router_model' | 'router_fp32' | 'router_state' | 'other'."""
    if EXPERT_RE.search(key):
        return 'expert'
    if ('mlp.router.' in key or 'mlp.experts.' in key) and not ROUTER_RE.search(key):
        raise ValueError(f'{key}: a Lory router / expert key the upcycle does not know how to treat')
    if ROUTER_RE.search(key):
        m = OPT_STATE_RE.match(key)
        if m:
            return 'router_fp32' if m.group(1) == 'fp32_param' else 'router_state'
        if not key.startswith('decoder.'):
            raise ValueError(f'{key}: router key that is neither a model weight nor optimizer state')
        return 'router_model'
    return 'other'


def router_model_key(key):
    """The model key a router key belongs to (strips ``optimizer.state.<name>.``)."""
    m = OPT_STATE_RE.match(key)
    return m.group(2) if m else key


def upcycle_state_dict(sd, num_experts, router_std=None, seed=1234):
    """Return a new flat state dict: experts tiled ``num_experts`` x along dim 0, routers re-initialized.

    ``sd`` maps checkpoint keys to tensors (or ``io.BytesIO`` objects, passed through). The warmup
    must have exactly one expert: every router tensor has ``shape[0] == 1``.
    """
    routers = {}  # model key -> fp32 init [E, H] (shared by the model weight and its fp32 copy)
    gen = torch.Generator().manual_seed(seed)
    out = {}
    counts = {'expert': 0, 'router_model': 0, 'router_fp32': 0, 'router_state': 0, 'other': 0}
    for key in sorted(sd):
        val = sd[key]
        kind = classify(key) if isinstance(val, torch.Tensor) else 'other'
        counts[kind] += 1
        if kind == 'expert':
            out[key] = val.repeat(num_experts, *([1] * (val.dim() - 1)))
            continue
        if kind == 'other':
            out[key] = val
            continue
        if val.dim() != 2 or val.shape[0] != 1:
            raise ValueError(
                f'{key}: router tensor of shape {tuple(val.shape)}; the warmup must have 1 expert '
                f'(router [1, H])'
            )
        hidden = val.shape[1]
        if kind == 'router_state':
            out[key] = torch.zeros((num_experts, hidden), dtype=val.dtype)
            continue
        mkey = router_model_key(key)
        if mkey not in routers:
            std = router_std if router_std is not None else 1.0 / math.sqrt(hidden)
            routers[mkey] = torch.empty((num_experts, hidden), dtype=torch.float32).normal_(
                0.0, std, generator=gen
            )
        out[key] = routers[mkey].to(val.dtype)
    if counts['expert'] == 0 or counts['router_model'] == 0:
        raise ValueError(f'no Lory expert / router keys found: {counts}')
    return out, counts


# ------------------------------------------------------------------------------------------------
# torch_dist (DCP) I/O, single process
# ------------------------------------------------------------------------------------------------
class _RawBytesLoadPlanner(DefaultLoadPlanner):
    """Keeps byte entries (Megatron ShardedObjects, already serialized) as raw ``io.BytesIO``."""

    def __init__(self):
        super().__init__(flatten_state_dict=False, flatten_sharded_tensors=False)

    def load_bytes(self, read_item, value):
        self.state_dict[read_item.dest_index.fqn] = io.BytesIO(value.read())


class _RawBytesSavePlanner(DefaultSavePlanner):
    """Writes ``io.BytesIO`` entries as they are (like Megatron's ``MCoreSavePlanner``)."""

    def __init__(self):
        super().__init__(flatten_state_dict=False, flatten_sharded_tensors=False)

    def transform_object(self, write_item, object):  # noqa: A002 (torch's signature)
        if write_item.type == WriteItemType.BYTE_IO:
            return object
        return super().transform_object(write_item, object)


def read_dcp(path, keys=None):
    """Entries of a torch_dist checkpoint directory: tensors (CPU) and raw byte objects.

    ``keys``: load only these keys (all if None; a missing key raises ``KeyError``)."""
    reader = FileSystemReader(path)
    md = reader.read_metadata()
    if getattr(md, 'mcore_data', None):
        raise ValueError(f'{path}: reformulated (mcore_data) tensors are not supported')
    sd = {}
    for key in md.state_dict_metadata if keys is None else keys:
        m = md.state_dict_metadata[key]
        if isinstance(m, TensorStorageMetadata):
            sd[key] = torch.empty(m.size, dtype=m.properties.dtype)
        elif isinstance(m, BytesStorageMetadata):
            sd[key] = io.BytesIO()
        else:  # pragma: no cover
            raise TypeError(f'{key}: unknown storage metadata {type(m)}')
    dcp_load(sd, storage_reader=reader, planner=_RawBytesLoadPlanner(), no_dist=True)
    return sd


def write_dcp(sd, path):
    for v in sd.values():
        if isinstance(v, io.BytesIO):
            v.seek(0)
    dcp_save(sd, storage_writer=FileSystemWriter(path), planner=_RawBytesSavePlanner(), no_dist=True)


# ------------------------------------------------------------------------------------------------
# Checkpoint directories
# ------------------------------------------------------------------------------------------------
def read_tracker(ckpt_dir):
    with open(os.path.join(ckpt_dir, TRACKER)) as f:
        text = f.read().strip()
    if not text.isdigit():
        raise ValueError(f'{ckpt_dir}/{TRACKER}: not an iteration: {text!r}')
    return int(text)


def iter_dir(ckpt_dir, iteration):
    return os.path.join(ckpt_dir, f'iter_{iteration:07d}')


ITER_NAME_RE = re.compile(r'^iter_(\d{7})(\..*)?$')   # also iter_X.upcycle_tmp / .offload-deleting


def later_iterations(dst, iteration):
    """Iterations above ``iteration`` that ``dst`` already holds: its tracker and any ``iter_*`` entry.

    A Lory run that has saved its own checkpoints has some; the upcycle must never write over it.
    """
    later = set()
    if os.path.exists(os.path.join(dst, TRACKER)):
        with open(os.path.join(dst, TRACKER)) as f:
            text = f.read().strip()
        if not text.isdigit() or int(text) > iteration:
            later.add(text)
    if os.path.isdir(dst):
        for name in os.listdir(dst):
            m = ITER_NAME_RE.match(name)
            if m and int(m.group(1)) > iteration:
                later.add(name)
    return sorted(later)


def upcycle(src, dst, num_experts=16, expect_iteration=None, seed=1234, router_std=None, force=False):
    """Write the upcycled checkpoint. Returns the iteration, or None if ``dst`` was already done.

    Refuses (``RuntimeError``), with or without ``force``, when ``dst`` holds anything newer than the
    source iteration: a Lory run that has saved its own checkpoints is never rewound."""
    iteration = read_tracker(src)
    later = later_iterations(dst, iteration)
    if later:
        raise RuntimeError(
            f'{dst} already holds iterations after the warmup ({iteration}): {later}. The Lory run has its '
            f'own checkpoints; the upcycle would rewind it. Nothing written.'
        )
    if os.path.exists(os.path.join(dst, TRACKER)) and not force:
        print(f'[upcycle] {dst} already has {TRACKER} ({read_tracker(dst)}): nothing to do', flush=True)
        return None
    if expect_iteration is not None and iteration != expect_iteration:
        raise ValueError(f'{src}: tracker says iteration {iteration}, expected {expect_iteration}')
    src_iter = iter_dir(src, iteration)
    if not os.path.isdir(src_iter):
        raise FileNotFoundError(f'{src_iter}: the tracker points here but the directory is not on local disk')
    print(f'[upcycle] reading {src_iter}', flush=True)
    sd = read_dcp(src_iter)
    new_sd, counts = upcycle_state_dict(sd, num_experts, router_std=router_std, seed=seed)
    del sd
    print(f'[upcycle] keys: {counts}', flush=True)
    shown = set()
    for key in sorted(new_sd):  # one example per kind
        kind = classify(key) if isinstance(new_sd[key], torch.Tensor) else 'other'
        if kind != 'other' and kind not in shown:
            shown.add(kind)
            print(f'[upcycle]   {kind}: {key} {tuple(new_sd[key].shape)} {new_sd[key].dtype}', flush=True)

    os.makedirs(dst, exist_ok=True)
    final = iter_dir(dst, iteration)
    tmp = final + '.upcycle_tmp'
    shutil.rmtree(tmp, ignore_errors=True)  # leftover of an interrupted run
    os.makedirs(tmp)
    write_dcp(new_sd, tmp)
    del new_sd
    # Non-DCP entries of the iteration directory (metadata.json, train_state.pt, run_config.yaml,
    # tokenizer/, ...). Iteration, scheduler and optimizer param groups are in the DCP byte
    # object ``common_state`` (copied raw above).
    for name in sorted(os.listdir(src_iter)):
        p = os.path.join(src_iter, name)
        if name.endswith('.distcp') or name == '.metadata':
            continue
        if os.path.isdir(p):
            shutil.copytree(p, os.path.join(tmp, name), symlinks=True)
        else:
            shutil.copy2(p, os.path.join(tmp, name))
    if os.path.exists(final):
        shutil.rmtree(final)
    os.rename(tmp, final)
    # Trackers last: their presence marks a complete upcycle.
    if os.path.exists(os.path.join(src, TRAIN_STATE_TRACKER)):
        shutil.copy2(os.path.join(src, TRAIN_STATE_TRACKER), os.path.join(dst, TRAIN_STATE_TRACKER))
    with open(os.path.join(dst, TRACKER + '.tmp'), 'w') as f:
        f.write(str(iteration))
    os.replace(os.path.join(dst, TRACKER + '.tmp'), os.path.join(dst, TRACKER))
    print(f'[upcycle] wrote {final} (iteration {iteration}, {num_experts} experts)', flush=True)
    return iteration


def peak_rss_gb():
    """Peak resident memory of this process (Linux ru_maxrss is in KiB)."""
    import resource

    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--src', required=True, help='warmup checkpoint directory (the --save dir)')
    ap.add_argument('--dst', required=True, help='Lory checkpoint directory (the --load dir of lory)')
    ap.add_argument('--num-experts', type=int, default=16)
    ap.add_argument('--expect-iteration', type=int, default=None)
    ap.add_argument('--seed', type=int, default=1234, help='router init seed')
    ap.add_argument('--router-std', type=float, default=None, help='default 1/sqrt(hidden) (fan-in)')
    ap.add_argument('--force', action='store_true',
                    help='rewrite even if dst has a tracker at the source iteration (never when dst holds a '
                         'later iteration: that is refused, force or not)')
    a = ap.parse_args(argv)
    try:
        upcycle(a.src, a.dst, a.num_experts, a.expect_iteration, a.seed, a.router_std, a.force)
    finally:
        print(f'[upcycle] peak RSS {peak_rss_gb():.1f} GiB', flush=True)
    return 0


if __name__ == '__main__':
    sys.exit(main())
