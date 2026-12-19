# CPU unit tests for --moe-log-expert-load (first-MoE-layer global expert load).
import os
import tempfile

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from megatron.core.transformer.moe.moe_logging import ExpertLoadTracker
from megatron.core.transformer.moe.moe_utils import (
    expert_load_stats,
    first_moe_layer_number,
    routing_map_to_tokens_per_expert,
)


def test_first_moe_layer_number():
    assert first_moe_layer_number([0] + [1] * 23, 24) == 2  # 1:23
    assert first_moe_layer_number([0] * 6 + [1] * 18, 24) == 7  # 6:18
    assert first_moe_layer_number(None, 24) == 1
    assert first_moe_layer_number(1, 24) == 1
    assert first_moe_layer_number([0, 0, 0], 3) is None


def test_counts_from_bool_map_dense_indices_and_padding():
    E = 4
    bool_map = torch.tensor(
        [[1, 1, 0, 0], [1, 0, 1, 0], [0, 1, 1, 0], [1, 1, 0, 0]], dtype=torch.bool
    )
    assert routing_map_to_tokens_per_expert(bool_map, E).tolist() == [3, 3, 2, 0]
    dense = torch.tensor([[0, 1], [0, 2], [1, 2], [0, 1]])
    assert routing_map_to_tokens_per_expert(dense, E).tolist() == [3, 3, 2, 0]
    # -1 = invalid route; padding row 3 removed
    dense_inv = torch.tensor([[0, -1], [0, 2], [1, 2], [0, 1]])
    pad = torch.tensor([False, False, False, True])
    assert routing_map_to_tokens_per_expert(dense_inv, E, pad).tolist() == [2, 1, 2, 0]
    assert routing_map_to_tokens_per_expert(bool_map, E, pad).tolist() == [2, 2, 2, 0]
    assert routing_map_to_tokens_per_expert(bool_map, E).dtype == torch.int64


def test_expert_load_stats():
    assert expert_load_stats(torch.tensor([10, 10, 10, 10])) == (1.0, 0, 40)
    mom, zero, total = expert_load_stats(torch.tensor([40, 0, 0, 0]))
    assert (mom, zero, total) == (4.0, 3, 40)
    assert expert_load_stats(torch.zeros(4, dtype=torch.int64)) == (0.0, 4, 0)


def test_tracker_accumulates_microbatches_without_group():
    tr = ExpertLoadTracker()
    assert tr.report(1) == ""  # nothing recorded
    tr.record(torch.tensor([1, 2, 0, 1]))
    tr.record(torch.tensor([3, 0, 0, 1]))  # second micro-batch
    log = tr.report(7)
    assert "max/mean: 2.000" in log and "zero-token experts: 1" in log and "routed: 8" in log
    assert tr.report(8) == ""  # cleared


class _Writer:
    def __init__(self):
        self.items = []

    def add_scalar(self, name, value, it):
        self.items.append((name, value, it))


def _worker(rank, world, path, out):
    dist.init_process_group("gloo", init_method=f"file://{path}", rank=rank, world_size=world)
    group = dist.new_group(list(range(world)))
    tr = ExpertLoadTracker()
    # each shard is fully collapsed on ONE expert, but together they are perfectly balanced
    for _ in range(2):  # two micro-batches
        counts = torch.zeros(4, dtype=torch.int64)
        counts[rank] = 5
        tr.record(counts, group)
    w = _Writer()
    log = tr.report(3, writer=w)
    if rank == 0:
        out.put((log, w.items))
    dist.destroy_process_group()


def test_global_reduction_collapsed_shards_balanced_globally():
    ctx = mp.get_context("spawn")
    out = ctx.Queue()
    with tempfile.TemporaryDirectory() as d:
        procs = [
            ctx.Process(target=_worker, args=(r, 4, os.path.join(d, "store"), out))
            for r in range(4)
        ]
        for p in procs:
            p.start()
        log, items = out.get(timeout=120)
        for p in procs:
            p.join(timeout=60)
            assert p.exitcode == 0
    # global counts [10,10,10,10]: ratio 1.0, no zero experts (a per-shard view would say 4.0 / 3)
    assert "max/mean: 1.000" in log and "zero-token experts: 0" in log and "routed: 40" in log
    names = {n: v for n, v, _ in items}
    assert names["moe/first_layer_max_over_mean"] == 1.0
    assert names["moe/first_layer_zero_experts"] == 0
    assert names["moe/first_layer_routed_tokens"] == 40
