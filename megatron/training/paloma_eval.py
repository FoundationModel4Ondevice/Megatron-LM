# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Paloma validation during training (``--paloma-manifest``, ``--paloma-interval N``).

Every ``N`` iterations (and at iteration 0 of a fresh run, unless ``--no-paloma-at-start``) each
Paloma subset built by ``examples/moe_baselines/tools/build_paloma.py`` is evaluated in full:

* **Stream.** A subset is one token stream: its documents in order, each ``BOS body EOD``
  (the training data's convention). ``T`` tokens give targets ``stream[1..T-1]``.
* **Rows.** Rows of ``seq_length`` (``S``) inputs with the next-token labels, like training
  samples (``GPTDataset`` with ``add_extra_token_to_sequence``): row ``i`` reads
  ``stream[iS : iS + S + 1]``, so consecutive rows share one token and every target is in exactly
  one row. The last row is right-aligned to the end of the stream (``stream[T-S-1 : T]``) and the
  targets an earlier row already scored are masked, so no row has padding tokens. Rows attend
  causally over the whole 8192 window across document boundaries, as in training.
* **Loss mask.** The training rule (``--eod-mask-loss``): the target after an input EOD (the next
  document's BOS) is not scored. So every document scores its body tokens and its EOD; the
  manifest's ``scored_targets`` is this count, and every evaluation checks the all-reduced number
  of scored targets equals it (exactly once: no repeats, no gaps).
* **Batches.** Rows are dealt to the data-parallel ranks ``micro_batch_size`` at a time; the last
  global batch is filled with fully-masked copies of row 0, so every rank runs the same number of
  forwards (expert-parallel dispatch is a collective).
* **Model input.** Batches go through the run's own ``forward_step`` (``pretrain_gpt.py``), so
  ``<chunk>`` markers (``--chunk-marker-interval``) are inserted exactly as in training and marker
  rows have loss mask 0: only real tokens are scored, the same targets for every model.
* **Numbers.** Per subset: loss = NLL sum (nats) / scored targets, bpb = NLL sum / (UTF-8 bytes of
  the subset's text x ln 2); and the macro averages over the subsets. Logged to stdout and to
  TensorBoard (``paloma/<subset>/loss``, ``paloma/<subset>/bpb``, ``paloma/macro_loss``,
  ``paloma/macro_bpb``, ``paloma/eval_seconds``).

Training is not touched: ``model.eval()`` and ``torch.no_grad()`` (routers update no aux-loss
state), no DataLoader (no global RNG draw), its own loss function (no rerun-state-machine checks),
and the caller clears the MoE trackers afterwards.
"""

from __future__ import annotations

import json
import math
import time
from functools import partial
from typing import Dict, Iterator, List, Optional, Tuple

import numpy as np
import torch

_SUBSETS: Optional[List[dict]] = None  # manifest entries with their memmapped streams


def paloma_due(
    iteration: int, interval: int, train_iters: Optional[int], exit_interval: Optional[int]
) -> bool:
    """Whether the Paloma eval runs after ``iteration``: every ``interval`` iterations, and also at
    the last iteration of the run (``train_iters`` reached or an ``exit_interval`` boundary, both
    before the final save) when that is not already an interval point. One eval per iteration."""
    if not interval:
        return False
    if iteration % interval == 0:
        return True
    if train_iters and iteration >= train_iters:
        return True
    return bool(exit_interval) and iteration % exit_interval == 0


def plan_rows(num_tokens: int, seq_length: int) -> List[Tuple[int, int]]:
    """Rows covering targets ``1..num_tokens-1`` of a stream exactly once.

    Returns ``(start, skip)`` per row: inputs ``stream[start : start + S]``, labels
    ``stream[start + 1 : start + S + 1]``; the first ``skip`` targets of the row were scored by an
    earlier row and are masked."""
    s = seq_length
    if num_tokens < s + 1:
        raise ValueError(f"stream of {num_tokens} tokens is shorter than one row ({s} + 1)")
    n = math.ceil((num_tokens - 1) / s)
    rows = []
    for i in range(n):
        start, skip = i * s, 0
        if start + s + 1 > num_tokens:
            start = num_tokens - s - 1
            skip = i * s - start
        rows.append((start, skip))
    return rows


def rank_rows(
    rows: List[Tuple[int, int]], dp_rank: int, dp_size: int, micro_batch_size: int
) -> List[List[Tuple[int, int]]]:
    """Micro-batches of ``rows`` for one data-parallel rank: global step ``k`` gives rank ``r`` rows
    ``k * dp_size * mbs + r * mbs + j``. Rows past the end are fully masked copies of row 0
    (``skip = -1``: make_batch masks the whole row), so every rank has the same count."""
    per_step = dp_size * micro_batch_size
    steps = math.ceil(len(rows) / per_step)
    pad = (rows[0][0], -1)  # skip -1 = fully masked
    out = []
    for k in range(steps):
        base = k * per_step + dp_rank * micro_batch_size
        out.append([rows[g] if g < len(rows) else pad for g in range(base, base + micro_batch_size)])
    return out


def make_batch(
    stream: np.ndarray, micro: List[Tuple[int, int]], seq_length: int, eod: int
) -> Dict[str, torch.Tensor]:
    """One micro-batch dict in the dataloader's layout (CPU tensors; get_batch moves them)."""
    s = seq_length
    win = np.stack([np.asarray(stream[a : a + s + 1], dtype=np.int64) for a, _ in micro])
    tokens = torch.from_numpy(win[:, :-1].copy())
    labels = torch.from_numpy(win[:, 1:].copy())
    loss_mask = torch.ones(tokens.shape, dtype=torch.float)
    for b, (_, skip) in enumerate(micro):
        if skip < 0:
            loss_mask[b] = 0.0
        elif skip:
            loss_mask[b, :skip] = 0.0
    loss_mask[tokens == eod] = 0.0  # --eod-mask-loss
    position_ids = torch.arange(s, dtype=torch.long).unsqueeze(0).expand(len(micro), s).contiguous()
    return {"tokens": tokens, "labels": labels, "loss_mask": loss_mask, "position_ids": position_ids}


def expected_scored_targets(stream: np.ndarray, eod: int) -> int:
    """Targets the rows score: all but the first token, minus those after an input EOD."""
    return int(len(stream) - 1 - np.count_nonzero(stream[:-1] == eod))


def load_manifest(path: str, only: Optional[str] = None) -> List[dict]:
    """Manifest entries (``only``: comma-separated subset names), each with its ``stream``."""
    with open(path) as f:
        man = json.load(f)
    entries = man["subsets"]
    if only:
        names = only.split(",")
        missing = set(names) - {e["name"] for e in entries}
        if missing:
            raise ValueError(f"--paloma-subsets: not in {path}: {sorted(missing)}")
        entries = [e for e in entries if e["name"] in names]
    for e in entries:
        stream = np.memmap(e["prefix"] + ".bin", dtype=np.int32, mode="r")
        if len(stream) != e["tokens"]:
            raise ValueError(f"paloma {e['name']}: .bin has {len(stream)} tokens, manifest {e['tokens']}")
        if expected_scored_targets(stream, man["eod"]) != e["scored_targets"]:
            raise ValueError(f"paloma {e['name']}: scored targets differ from the manifest")
        e["stream"] = stream
        e["eod"] = man["eod"]
    return entries


def _paloma_loss(loss_mask: torch.Tensor, output_tensor: torch.Tensor, *, model=None):
    """Per-micro-batch NLL sum (float64) and scored-target count; no rerun checks."""
    mask = loss_mask.view(-1)
    nll = torch.sum(output_tensor.view(-1).double() * mask.double())
    count = mask.sum()
    return nll.float(), count.detach().to(torch.int), {
        "paloma": torch.stack([nll.detach(), count.detach().double()])
    }


def _iterate(entry, dp_rank, dp_size, mbs, seq_length) -> Tuple[Iterator[dict], int]:
    rows = plan_rows(entry["tokens"], seq_length)
    micros = rank_rows(rows, dp_rank, dp_size, mbs)
    it = (make_batch(entry["stream"], m, seq_length, entry["eod"]) for m in micros)
    return it, len(micros)


def evaluate_paloma(
    forward_step_func, model, config, iteration: int, forward_backward_func, **fb_kwargs
) -> Dict[str, float]:
    """Evaluate every subset once; log to stdout and TensorBoard. Returns the logged scalars."""
    from megatron.core.rerun_state_machine import RerunMode, get_rerun_state_machine
    from megatron.core.utils import get_attr_wrapped_model
    from megatron.training import get_args, print_rank_0
    from megatron.training.global_vars import get_run_config, get_tensorboard_writer
    from megatron.training.training import _suspend_seqlen_stats_recording

    global _SUBSETS
    args = get_args()
    cfg = get_run_config()
    if _SUBSETS is None:
        _SUBSETS = load_manifest(args.paloma_manifest, args.paloma_subsets)
    seq_length = args.seq_length
    mbs = args.paloma_micro_batch_size or args.micro_batch_size
    pgc = get_attr_wrapped_model(model[0], "pg_collection")
    if pgc is None:
        from megatron.core.process_groups_config import ProcessGroupCollection

        pgc = ProcessGroupCollection.use_mpu_process_groups()
    dp_group = pgc.dp_cp
    dp_rank, dp_size = dp_group.rank(), dp_group.size()
    step_func = partial(forward_step_func, loss_func=_paloma_loss)

    torch.cuda.synchronize()
    t0 = time.time()
    for m in model:
        m.eval()
    rerun = get_rerun_state_machine()
    rerun_mode = rerun.get_mode()
    rerun.set_mode(RerunMode.DISABLED)
    timers = config.timers
    config.timers = None
    totals = torch.zeros(len(_SUBSETS), 2, dtype=torch.float64, device="cuda")
    subset_seconds, rows_per_rank = [], []
    probe = None
    if getattr(args, "les_probe", False):
        from megatron.training.les_probe import LesProbe

        probe = LesProbe(
            model[0],
            depths=[int(v) for v in args.les_probe_depths.split(",")],
            slots=[int(v) for v in args.les_probe_slots.split(",")],
        ).attach()
    try:
        with torch.no_grad(), _suspend_seqlen_stats_recording():
            for i, e in enumerate(_SUBSETS):
                ts = time.time()
                it, n_micro = _iterate(e, dp_rank, dp_size, mbs, seq_length)
                if probe is not None:
                    probe.arm(min(args.les_probe_micro_batches, n_micro))
                loss_dicts = forward_backward_func(
                    forward_step_func=step_func,
                    data_iterator=it,
                    model=model,
                    num_microbatches=n_micro,
                    seq_length=cfg.model.transformer.max_seq_length_per_sample,
                    micro_batch_size=mbs,
                    forward_only=True,
                    **fb_kwargs,
                )
                for d in loss_dicts:
                    totals[i] += d["paloma"].view(-1)
                torch.cuda.synchronize()
                subset_seconds.append(time.time() - ts)
                rows_per_rank.append(n_micro * mbs)
        torch.distributed.all_reduce(totals, group=dp_group)
    finally:
        if probe is not None:
            probe.detach()
        config.timers = timers
        rerun.set_mode(rerun_mode)
        for m in model:
            m.train()
    # Return evaluation's cached blocks to the driver before training resumes (NCCL allocates
    # from the driver directly; see evaluate()).
    torch.cuda.empty_cache()
    torch.cuda.synchronize()
    seconds = time.time() - t0

    totals = totals.cpu().tolist()
    out: Dict[str, float] = {}
    losses, bpbs, lines = [], [], []
    for e, (nll, count), sec, rows in zip(_SUBSETS, totals, subset_seconds, rows_per_rank):
        if int(round(count)) != e["scored_targets"]:
            raise RuntimeError(
                f"paloma {e['name']}: scored {count} targets, manifest {e['scored_targets']} "
                f"(rows must score every target exactly once)"
            )
        loss = nll / count
        bpb = nll / (e["utf8_bytes"] * math.log(2))
        losses.append(loss)
        bpbs.append(bpb)
        out[f"paloma/{e['name']}/loss"] = loss
        out[f"paloma/{e['name']}/bpb"] = bpb
        lines.append(
            f"  {e['name']:<32s} loss {loss:.5f}  bpb {bpb:.5f}  targets {int(count):,}  "
            f"rows/rank {rows}  {sec:.1f}s"
        )
    out["paloma/macro_loss"] = sum(losses) / len(losses)
    out["paloma/macro_bpb"] = sum(bpbs) / len(bpbs)
    out["paloma/eval_seconds"] = seconds
    print_rank_0(
        f"[paloma] iteration {iteration}: macro loss {out['paloma/macro_loss']:.5f} "
        f"macro bpb {out['paloma/macro_bpb']:.5f} over {len(losses)} subsets, "
        f"{seconds:.1f}s (micro batch {mbs} x DP {dp_size})\n" + "\n".join(lines)
    )
    writer = get_tensorboard_writer()
    if probe is not None:
        # Collective (all-reduce over the DP group): every rank calls it.
        out.update(probe.report(iteration, None, dp_group, printer=print_rank_0))
    if writer:
        for k, v in out.items():
            writer.add_scalar(k, v, iteration)
        writer.flush()
    return out
