# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
"""LES probe (megatron/training/les_probe.py): pure functions, on CPU."""
import pytest
import torch

from megatron.training.les_probe import (
    les_plain_prediction,
    lru_window_loads,
    prefetch_recall,
    routing_map_to_bool,
)


def _maps(seq):
    """[S, 1, 1, E] bool from a list of expert-id lists (E = 8)."""
    m = torch.zeros(len(seq), 1, 1, 8, dtype=torch.bool)
    for t, ids in enumerate(seq):
        m[t, 0, 0, ids] = True
    return m


def test_routing_map_to_bool_from_indices():
    idx = torch.tensor([[0, 3], [2, -1]])
    got = routing_map_to_bool(idx, 4)
    assert got.tolist() == [[True, False, False, True], [False, False, True, False]]
    b = torch.rand(5, 4) > 0.5
    assert routing_map_to_bool(b, 4) is b


def test_plain_prediction_is_router_on_previous_hidden():
    torch.manual_seed(0)
    w = torch.randn(8, 16)
    h = torch.randn(5, 2, 16)
    idx = les_plain_prediction(w, h, 3)
    assert idx.shape == (5, 2, 3)
    assert torch.equal(idx, (h @ w.t()).topk(3, -1).indices)
    bias = torch.zeros(8)
    bias[7] = 100.0
    assert (les_plain_prediction(w, h, 3, bias)[..., 0] == 7).all()
    # sigmoid routers (token_qb): the bias is in score space
    bias = torch.linspace(-0.5, 0.5, 8)
    want = (torch.sigmoid(h @ w.t()) + bias).topk(3, -1).indices
    assert torch.equal(les_plain_prediction(w, h, 3, bias, "sigmoid"), want)
    assert not torch.equal(les_plain_prediction(w, h, 3, bias), want)


def test_prefetch_recall():
    true = _maps([[0, 1], [2, 3]])
    pred = torch.tensor([[[[0, 5]]], [[[2, 3]]]])
    hit, used = prefetch_recall(true, pred).tolist()
    assert (hit, used) == (3.0, 4.0)


def test_lru_loads_repeated_and_alternating():
    # Same two experts every token: 2 loads at the start, none after.
    loads, _ = lru_window_loads(_maps([[0, 1]] * 6), [2, 4])
    assert loads.tolist() == [2.0, 2.0]
    # Alternating disjoint pairs: a 2-slot window reloads every token, a 4-slot window never.
    loads, _ = lru_window_loads(_maps([[0, 1], [2, 3]] * 3), [2, 4])
    assert loads.tolist() == [12.0, 4.0]


def test_lru_evicts_least_recently_used():
    # Window of 3: after {0,1},{2},{3} expert 0 or 1 is evicted first; 2 and 3 stay.
    seq = [[0, 1], [2], [3], [2], [3], [1], [0]]
    loads, _ = lru_window_loads(_maps(seq), [3])
    # t0: 2 loads, t1: 1, t2: 1 (evicts 0; later id = more recent, so 1 stays), t3: 0, t4: 0,
    # t5: 0 (1 still resident: window = {1, 2, 3}), t6: 1 (0 was evicted).
    assert loads.tolist() == [5.0]


def test_lru_matches_python_reference():
    torch.manual_seed(1)
    S, B, L, E, k = 40, 2, 3, 8, 2
    maps = torch.zeros(S, B, L, E, dtype=torch.bool).scatter_(
        -1, torch.rand(S, B, L, E).topk(k, -1).indices, True
    )
    pred = torch.rand(S, B, L, E).topk(4, -1).indices
    slots, depths = [2, 3, 5], [2, 4]
    loads, blocking = lru_window_loads(maps, slots, pred, depths)
    for i, n in enumerate(slots):
        ref_l, ref_b = 0, [0] * len(depths)
        for b in range(B):
            for l in range(L):
                order = []  # least recent first
                for t in range(S):
                    need = maps[t, b, l].nonzero().flatten().tolist()
                    resident = set(order[-n:])
                    for e in need:
                        if e not in resident:
                            ref_l += 1
                            for j, d in enumerate(depths):
                                if e not in pred[t, b, l, :d].tolist():
                                    ref_b[j] += 1
                    for e in sorted(need):
                        if e in order:
                            order.remove(e)
                        order.append(e)
        assert loads[i].item() == ref_l, (n, loads[i].item(), ref_l)
        assert blocking[i].tolist() == [float(v) for v in ref_b], n


def test_perfect_prefetch_has_no_blocking_loads():
    torch.manual_seed(2)
    S, B, L, E, k = 30, 1, 2, 8, 2
    idx = torch.rand(S, B, L, E).topk(k, -1).indices
    maps = torch.zeros(S, B, L, E, dtype=torch.bool).scatter_(-1, idx, True)
    loads, blocking = lru_window_loads(maps, [2], idx, [k])
    assert loads.item() > 0 and blocking.item() == 0.0


def test_blocking_never_exceeds_loads_and_falls_with_depth():
    torch.manual_seed(3)
    S, B, L, E = 50, 2, 2, 8
    maps = torch.zeros(S, B, L, E, dtype=torch.bool).scatter_(
        -1, torch.rand(S, B, L, E).topk(2, -1).indices, True
    )
    pred = torch.rand(S, B, L, E).topk(6, -1).indices
    loads, blocking = lru_window_loads(maps, [2, 4], pred, [2, 4, 6])
    assert (blocking <= loads[:, None]).all()
    assert (blocking[:, 1:] <= blocking[:, :-1]).all()
