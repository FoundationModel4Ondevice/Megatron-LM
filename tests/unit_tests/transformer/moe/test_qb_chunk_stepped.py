# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
"""Global-batch Quantile Balancing (Kimi K3) on chunk routing and Stepped MoE (F6, decision 35).

CPU (pure functions, config):
    research/runs/tools/ctest.sh python -m pytest tests/unit_tests/transformer/moe/test_qb_chunk_stepped.py -q
The router-level tests (TopKRouter allocates its buffers on CUDA) are in
test_qb_chunk_stepped_gpu.py.
"""
import pytest
import torch

from megatron.core.transformer.moe.chunk_router import pool_routing_logits
from megatron.core.transformer.moe.moe_utils import (
    get_updated_expert_bias_with_quantile,
    topk_routing_with_score_function,
)
from megatron.core.transformer.moe.stepped import (
    compute_stepped_routing,
    stepped_layer_route,
    stepped_qb_select,
)

E, K, BINS = 8, 2, 64


def _qb(logits, bias, hist=None, bounds=None, mask=None, dense=False):
    return topk_routing_with_score_function(
        logits,
        K,
        score_function="sigmoid",
        expert_bias=bias,
        qb_histogram=hist,
        qb_bin_bounds=bounds,
        qb_count_mask=mask,
        dense_output=dense,
        allow_batch_invariant_sigmoid_topk=False,
    )


def _bias(seed=0):
    g = torch.Generator().manual_seed(seed)
    b = torch.randn(E, generator=g) * 0.1
    return b - b.mean()


BOUNDS = torch.tensor([-1.1, 1.1])


# ---------------------------------------------------------------------------------------------
# qb_count_mask: rows left out of the K3 histogram, still routed
# ---------------------------------------------------------------------------------------------
def test_count_mask_histogram_equals_subset_and_routing_unchanged():
    torch.manual_seed(0)
    n = 53
    logits = torch.randn(n, E) * 2
    bias = _bias()
    mask = torch.rand(n) > 0.3
    h_mask = torch.zeros(E, BINS, dtype=torch.int32)
    probs_m, map_m = _qb(logits, bias, h_mask, BOUNDS, mask)
    h_sub = torch.zeros(E, BINS, dtype=torch.int32)
    _qb(logits[mask], bias, h_sub, BOUNDS)
    assert torch.equal(h_mask, h_sub)
    assert int(h_mask.sum()) == int(mask.sum()) * E
    assert (h_mask.sum(1) == int(mask.sum())).all()  # one margin per counted row and expert
    # every row is still routed, exactly as without a histogram
    probs_ref, map_ref = _qb(logits, bias)
    assert torch.equal(map_m, map_ref)
    torch.testing.assert_close(probs_m, probs_ref)


def test_count_mask_logit_span_only_counted_rows():
    logits = torch.zeros(4, E)
    logits[0, 0] = 9.0  # masked row with a large range
    logits[1, 1] = 2.0
    mask = torch.tensor([False, True, True, True])
    span = torch.zeros(())
    hist = torch.zeros(E, BINS, dtype=torch.int32)
    topk_routing_with_score_function(
        logits, K, score_function="sigmoid", expert_bias=torch.zeros(E), qb_histogram=hist,
        qb_bin_bounds=torch.tensor([-8.0, 8.0]), qb_bias_space="logit", qb_logit_span=span,
        qb_count_mask=mask, allow_batch_invariant_sigmoid_topk=False,
    )
    assert span.item() == pytest.approx(2.0)


@pytest.mark.parametrize(
    "kw,match",
    [
        (dict(qb_histogram=None, qb_bin_bounds=None), "needs a Quantile Balancing histogram"),
        (dict(mask=torch.ones(5, dtype=torch.bool)), "must be bool"),
        (dict(mask=torch.ones(6, dtype=torch.int32)), "must be bool"),
    ],
)
def test_count_mask_rejects_bad_input(kw, match):
    logits = torch.randn(6, E)
    mask = kw.pop("mask", torch.ones(6, dtype=torch.bool))
    args = dict(qb_histogram=torch.zeros(E, BINS, dtype=torch.int32), qb_bin_bounds=BOUNDS)
    args.update(kw)
    with pytest.raises(ValueError, match=match):
        topk_routing_with_score_function(
            logits, K, score_function="sigmoid", expert_bias=torch.zeros(E),
            qb_count_mask=mask, **args,
        )


def test_count_mask_rejects_fused():
    with pytest.raises(ValueError, match="fused"):
        topk_routing_with_score_function(
            torch.randn(6, E), K, score_function="sigmoid", expert_bias=torch.zeros(E),
            qb_histogram=torch.zeros(E, BINS, dtype=torch.int32), qb_bin_bounds=BOUNDS,
            qb_count_mask=torch.ones(6, dtype=torch.bool), fused=True,
        )


# ---------------------------------------------------------------------------------------------
# Counting unit: one margin per token row = per routing decision weighted by its tokens
# ---------------------------------------------------------------------------------------------
@pytest.mark.parametrize("C", [1, 16])
def test_token_rows_give_the_per_decision_bias_for_fixed_chunks(C):
    """Each chunk decision repeated on its C token rows: the histogram is C x the per-decision
    histogram and the recovered K3 bias / bounds are identical (target rank and interpolation
    both scale by C)."""
    torch.manual_seed(1)
    decisions = torch.randn(300, E) * 1.5
    bias = _bias(1)
    h_dec = torch.zeros(E, BINS, dtype=torch.int32)
    _qb(decisions, bias, h_dec, BOUNDS)
    h_tok = torch.zeros(E, BINS, dtype=torch.int32)
    _qb(decisions.repeat_interleave(C, 0), bias, h_tok, BOUNDS)
    assert torch.equal(h_tok, h_dec * C)
    b_dec, bb_dec = get_updated_expert_bias_with_quantile(h_dec, BOUNDS, bias, K)
    b_tok, bb_tok = get_updated_expert_bias_with_quantile(h_tok, BOUNDS, bias, K)
    torch.testing.assert_close(b_tok, b_dec, rtol=0, atol=1e-6)
    torch.testing.assert_close(bb_tok, bb_dec, rtol=0, atol=1e-6)


def test_token_rows_weight_unequal_decisions_by_their_tokens():
    """Marker routing: a marker's decision covers 17 rows (its chunk + the next marker), the last
    one 16. Token-row counting = each decision weighted by the rows (the expert load) it routes."""
    torch.manual_seed(2)
    decisions = torch.randn(40, E)
    bias = _bias(2)
    reps = torch.full((40,), 17)
    reps[-1] = 16
    h_tok = torch.zeros(E, BINS, dtype=torch.int32)
    _qb(decisions.repeat_interleave(reps, 0), bias, h_tok, BOUNDS)
    h_all = torch.zeros(E, BINS, dtype=torch.int32)
    _qb(decisions, bias, h_all, BOUNDS)
    h_but_last = torch.zeros(E, BINS, dtype=torch.int32)
    _qb(decisions[:-1], bias, h_but_last, BOUNDS)
    assert torch.equal(h_tok, 16 * h_all + h_but_last)  # 16 rows each, +1 for all but the last


# ---------------------------------------------------------------------------------------------
# Chunk routing + QB: the bias moves a whole chunk, shared-only rows stay out, causality
# ---------------------------------------------------------------------------------------------
def _chunk_qb(logits, C, pooling, bias, hist=None):
    """What ChunkTopKRouter does under QB (minus the dispatcher fix-up): pooled logits, the stock
    QB routing with the shared-only rows as padding."""
    pooled, shared = pool_routing_logits(logits, C, 0, pooling)
    s, b = shared.shape
    probs, rmap = _qb(
        pooled.reshape(s * b, E), bias, hist, BOUNDS if hist is not None else None,
        (~shared).reshape(-1) if hist is not None else None,
    )
    return probs.view(s, b, E), rmap.view(s, b, E), shared


@pytest.mark.parametrize("C,pooling", [(16, "mean"), (1, "last")])
def test_chunk_bias_applies_to_whole_chunk_and_histogram_skips_shared(C, pooling):
    torch.manual_seed(3)
    S, B = 64, 3
    logits = torch.randn(S, B, E)
    bias = torch.zeros(E)
    bias[5] = 2.0  # > any sigmoid gap: expert 5 is in every routed row's top-k
    hist = torch.zeros(E, BINS, dtype=torch.int32)
    _, rmap, shared = _chunk_qb(logits, C, pooling, bias, hist)
    routed = ~shared
    assert rmap[routed][:, 5].all()
    assert int(hist.sum()) == int(routed.sum()) * E == (S - C) * B * E
    # every token row of a chunk carries the chunk's decision
    for c in range(1, S // C):
        rows = rmap[c * C : (c + 1) * C]
        assert (rows == rows[:1]).all()
    # without the bias expert 5 is not always chosen (the bias, not the logits, did it)
    _, rmap0, _ = _chunk_qb(logits, C, pooling, torch.zeros(E))
    assert not rmap0[routed][:, 5].all()


@pytest.mark.parametrize("C,pooling", [(16, "mean"), (16, "last"), (1, "last")])
def test_chunk_qb_causal_with_bias(C, pooling):
    """With a nonzero K3 bias, changing the router logits after position t keeps the selection
    and probs of every row <= t (the bias comes from earlier global batches only)."""
    torch.manual_seed(4)
    S, B = 64, 2
    logits = torch.randn(S, B, E)
    bias = _bias(4) * 5
    base_p, base_m, _ = _chunk_qb(logits, C, pooling, bias)
    for t in (0, C - 1, C, 3 * C + (C // 2), S - 2):
        y = logits.clone()
        y[t + 1 :] += 3 * torch.randn_like(y[t + 1 :])
        p, m, _ = _chunk_qb(y, C, pooling, bias)
        assert torch.equal(m[: t + 1], base_m[: t + 1]), t
        assert torch.equal(p[: t + 1], base_p[: t + 1]), t


# ---------------------------------------------------------------------------------------------
# Stepped + QB: bias on the selection (sigmoid score + bias), λ (gradient path) unbiased
# ---------------------------------------------------------------------------------------------
SEG, L_MOE = 16, 3


def _routing(seed=5, ns=6, b=3):
    torch.manual_seed(seed)
    logits = (torch.randn(ns, b, L_MOE, E) * 1.75).requires_grad_()
    return logits, compute_stepped_routing(logits, K, 0.1, SEG)


def test_stepped_qb_zero_bias_equals_lambda_topk():
    _, r = _routing()
    for layer in range(L_MOE):
        ls = r.logits[:, :, layer].reshape(-1, E)
        idx = stepped_qb_select(ls, K, torch.zeros(E))
        ref = r.idx[:, :, layer].reshape(-1, K)
        assert torch.equal(idx.sort(-1).values, ref.sort(-1).values)


def test_stepped_qb_bias_moves_selection_not_gradient():
    """The biased selection changes the forward mask; the backward is still λ's (the unbiased
    SoftTopK), and the histogram counts one margin per unmasked segment row."""
    logits, r = _routing()
    ns, b = r.logits.shape[:2]
    layer = 1
    ls = r.logits[:, :, layer].reshape(-1, E)
    bias = torch.zeros(E)
    bias[3] = 2.0
    hist = torch.zeros(E, BINS, dtype=torch.int32)
    mask = torch.ones(ns * b, dtype=torch.bool)
    mask[:b] = False  # e.g. padding segments
    idx = stepped_qb_select(ls, K, bias, hist, BOUNDS, mask).view(ns, b, K)
    assert int(hist.sum()) == int(mask.sum()) * E
    assert (idx == 3).any(-1).all()
    probs, rmap, lam_tok, _ = stepped_layer_route(r, layer, E, 0.25, idx=idx)
    assert rmap[:, 3].all()
    assert torch.equal(probs.detach(), rmap.float() * 0.25)
    probs_u, rmap_u, lam_tok_u, _ = stepped_layer_route(r, layer, E, 0.25)
    assert not torch.equal(rmap, rmap_u)
    torch.testing.assert_close(lam_tok, lam_tok_u)
    w = torch.randn_like(probs)
    g_biased = torch.autograd.grad((w * probs).sum(), logits, retain_graph=True)[0]
    g_unbiased = torch.autograd.grad((w * probs_u).sum(), logits, retain_graph=True)[0]
    g_lam = torch.autograd.grad((w * lam_tok).sum(), logits)[0]
    torch.testing.assert_close(g_biased, g_unbiased)
    torch.testing.assert_close(g_biased, 0.25 * g_lam)


def test_stepped_qb_select_histogram_only_when_given():
    """Indices are int64 without grad; without a histogram nothing is accumulated anywhere (the
    eval / no-grad gate is SteppedRouter._qb_select, pinned on GPU in
    test_stepped_router_histogram_gate); with one, every row adds one margin per expert."""
    _, r = _routing()
    ls = r.logits[:, :, 0].reshape(-1, E)
    hist = torch.zeros(E, BINS, dtype=torch.int32)
    idx = stepped_qb_select(ls, K, _bias())
    assert idx.dtype == torch.int64 and not idx.requires_grad and idx.shape == (ls.shape[0], K)
    assert int(hist.sum()) == 0
    idx2 = stepped_qb_select(ls, K, _bias(), hist, BOUNDS)
    assert torch.equal(idx, idx2)  # the histogram never changes the selection
    assert int(hist.sum()) == ls.shape[0] * E


# ---------------------------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------------------------
QB = dict(
    moe_router_load_balancing_type="quantile_balancing",
    moe_router_quantile_balancing_estimation_scope="global_batch",
    moe_router_qb_num_bins=1000,
    moe_aux_loss_coeff=0.0,
    moe_router_score_function="sigmoid",
)


def _chunk_cfg(**kw):
    from megatron.core.transformer.transformer_config import TransformerConfig

    base = dict(
        num_layers=1, hidden_size=16, num_attention_heads=4, num_moe_experts=E,
        moe_router_topk=K, moe_chunk_size=16, moe_chunk_pooling="mean",
        moe_token_dispatcher_type="alltoall",
    )
    base.update(kw)
    return TransformerConfig(**base)


def _stepped_cfg(**kw):
    from megatron.core.transformer.transformer_config import TransformerConfig

    base = dict(
        num_layers=4, hidden_size=16, num_attention_heads=4, num_moe_experts=E,
        moe_ffn_hidden_size=16, moe_shared_expert_intermediate_size=16, moe_router_topk=K,
        moe_layer_freq=[0, 1, 1, 1], moe_stepped=True, add_bias_linear=False,
        moe_token_dispatcher_type="alltoall",
    )
    base.update(kw)
    return TransformerConfig(**base)


@pytest.mark.parametrize("make", [_chunk_cfg, _stepped_cfg], ids=["chunk", "stepped"])
def test_config_accepts_global_batch_qb(make):
    cfg = make(**QB)
    assert cfg.moe_router_load_balancing_type == "quantile_balancing"
    # also with the list form the CLI produces
    make(**{**QB, "moe_router_load_balancing_type": ["quantile_balancing"],
            "moe_aux_loss_coeff": [0.0]})


@pytest.mark.parametrize("make", [_chunk_cfg, _stepped_cfg], ids=["chunk", "stepped"])
@pytest.mark.parametrize(
    "bad,match",
    [
        (dict(moe_router_quantile_balancing_estimation_scope="micro_batch",
              moe_router_score_function="softmax"), "global_batch"),
        (dict(moe_router_qb_bias_space="logit"), "bias_space|Logit-space"),
    ],
)
def test_config_rejects_other_qb(make, bad, match):
    with pytest.raises(ValueError, match=match):
        make(**{**QB, **bad})


def test_chunk_config_score_function_rules():
    with pytest.raises(ValueError, match="sigmoid"):
        _chunk_cfg(moe_router_score_function="sigmoid")  # sigmoid only with QB
    with pytest.raises(ValueError, match="sigmoid"):
        # global-batch QB itself needs sigmoid (stock rule, also chunk rule)
        _chunk_cfg(**{**QB, "moe_router_score_function": "softmax"})
