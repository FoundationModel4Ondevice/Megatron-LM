# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
import pytest
import torch

from megatron.core.transformer.moe.chunk_router import (
    chunk_anchor_positions,
    pool_anchor_logits,
    pool_routing_logits,
    round_robin_routing_map,
)
from tests.unit_tests.transformer.moe.chunk_router_reference import galvatron_chunk_ref as ref

S, B, E = 64, 2, 8


def _logits(seed=0):
    g = torch.Generator().manual_seed(seed)
    return torch.randn(S, B, E, generator=g)


@pytest.mark.parametrize("C", [1, 16])
@pytest.mark.parametrize("lead", [0, 2])
@pytest.mark.parametrize("pooling", ["last", "mean"])
def test_matches_galvatron(C, lead, pooling):
    x = _logits()
    anchor = chunk_anchor_positions(S, C, lead, torch.device("cpu"))
    r_anchor = ref.chunk_anchor_positions(S, C, lead, torch.device("cpu"))
    assert torch.equal(anchor, r_anchor)
    pooled, shared_only = pool_anchor_logits(x, C, lead, pooling)
    assert torch.equal(pooled, ref.pool_anchor_logits(x, r_anchor, C, pooling))
    assert shared_only.shape == (S, B) and shared_only.dtype == torch.bool
    assert torch.equal(shared_only[:, 0], r_anchor < 0)


def test_anchor_values_and_shared_only():
    a = chunk_anchor_positions(40, 16, 0, torch.device("cpu"))
    assert a[0].item() == -1 and a[15].item() == -1 and a[16].item() == 15 and a[32].item() == 31
    a1 = chunk_anchor_positions(5, 1, 0, torch.device("cpu"))
    assert a1.tolist() == [-1, 0, 1, 2, 3]
    _, so = pool_anchor_logits(_logits(), 1, 0, "last")
    assert so[0].all() and not so[1:].any()  # Next MoE: only token 0 is shared-only
    _, so = pool_anchor_logits(_logits(), 16, 0, "mean")
    assert so[:16].all() and not so[16:].any()


def test_mean_window_and_last():
    x = _logits()
    pooled, _ = pool_anchor_logits(x, 16, 0, "mean")
    torch.testing.assert_close(pooled[16:32], x[0:16].mean(0, keepdim=True).expand(16, B, E))
    torch.testing.assert_close(pooled[32:48], x[16:32].mean(0, keepdim=True).expand(16, B, E))
    last, _ = pool_anchor_logits(x, 16, 0, "last")
    assert torch.equal(last[16:32], x[15:16].expand(16, B, E))
    # C=1: route_prev, token t uses token t-1
    p1, _ = pool_anchor_logits(x, 1, 0, "mean")
    assert torch.equal(p1[1:], x[:-1])


@pytest.mark.parametrize("C,lead", [(1, 0), (16, 0), (16, 3), (4, 1)])
@pytest.mark.parametrize("pooling", ["last", "mean"])
def test_causality_no_future_leak(C, lead, pooling):
    x = _logits(1)
    base, shared = pool_anchor_logits(x, C, lead, pooling)
    for t in range(S):
        if shared[t, 0]:
            continue  # shared-only rows read position 0 as a placeholder; the router masks them
        start = (t // C) * C  # >= start of t's own chunk (== t for C=1)
        y = x.clone()
        y[start:] += torch.randn_like(y[start:]) * 10
        out, _ = pool_anchor_logits(y, C, lead, pooling)
        assert torch.equal(out[t], base[t]), f"leak at t={t} (C={C}, lead={lead}, {pooling})"


# --- B2: the router's pooling cuts the shared-only placeholders (CPU) ---


@pytest.mark.parametrize("C,pooling", [(16, "mean"), (16, "last"), (1, "last"), (1, "mean")])
def test_placeholder_gradient_cut(C, pooling):
    """pool_anchor_logits keeps the placeholder in the graph (d sum / d logits[0] = 17 for C=16
    mean, 2 for C=1); pool_routing_logits must leave only the legitimate gradient."""
    x = _logits(2).requires_grad_(True)
    raw, _ = pool_anchor_logits(x, C, 0, pooling)
    (g_raw,) = torch.autograd.grad(raw.sum(), x)
    pooled, shared = pool_routing_logits(x, C, 0, pooling)
    assert torch.equal(pooled[shared], torch.zeros_like(pooled[shared]))
    assert torch.equal(pooled[~shared], raw[~shared])
    pooled.sum().backward()
    g = x.grad
    if C == 16 and pooling == "mean":
        assert g_raw[0, 0, 0].item() == pytest.approx(17.0)  # the B1 leak this cut removes
        # rows 0..15 are each read by the 16 rows of chunk 1 with weight 1/16 -> exactly 1
        torch.testing.assert_close(g[:16], torch.ones_like(g[:16]))
    elif C == 16 and pooling == "last":
        assert g_raw[0, 0, 0].item() == pytest.approx(16.0)
        assert torch.equal(g[:15], torch.zeros_like(g[:15]))  # nobody anchors on 0..14
        torch.testing.assert_close(g[15], torch.full_like(g[15], 16.0))  # chunk 1's 16 rows
    else:  # C = 1: token t routed by t-1, only t = 1 reads position 0
        assert g_raw[0, 0, 0].item() == pytest.approx(2.0)
        torch.testing.assert_close(g[0], torch.ones_like(g[0]))
    # rows after the first chunk are unaffected by the cut
    torch.testing.assert_close(g[C:-C], g_raw[C:-C])


def test_round_robin_routing_map():
    m = round_robin_routing_map(5, 8, 3, torch.device("cpu"))
    assert m.sum(1).tolist() == [3] * 5
    assert m[0].nonzero().flatten().tolist() == [0, 1, 2]
    assert m[1].nonzero().flatten().tolist() == [3, 4, 5]
    assert m[2].nonzero().flatten().tolist() == [0, 6, 7]


def _chunk_config(**kw):
    from megatron.core.transformer.transformer_config import TransformerConfig

    base = dict(
        num_layers=1,
        hidden_size=16,
        num_attention_heads=4,
        num_moe_experts=8,
        moe_router_topk=2,
        moe_chunk_size=16,
        moe_chunk_pooling="mean",
        moe_token_dispatcher_type="alltoall",
    )
    base.update(kw)
    return TransformerConfig(**base)


def test_chunk_config_validation():
    assert _chunk_config().moe_chunk_size == 16
    assert _chunk_config(moe_chunk_size=1, moe_chunk_pooling="last").moe_chunk_lead == 0
    bad = [
        dict(moe_router_score_function="sigmoid"),
        dict(moe_expert_capacity_factor=1.0),
        dict(moe_chunk_lead=16),
        dict(moe_chunk_lead=-2),
        dict(moe_chunk_pooling="max"),
        dict(context_parallel_size=2),
        dict(moe_router_load_balancing_type="sinkhorn"),
        dict(moe_token_dispatcher_type="flex"),
    ]
    for kw in bad:
        with pytest.raises(ValueError, match="moe_chunk_size|Chunk routing"):
            _chunk_config(**kw)

