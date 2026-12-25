# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
"""CAPE-MoE (arXiv 2612.24005) pure functions and config checks, on CPU.

The router wired into MoELayer / TransformerBlock / GPTModel needs CUDA: test_cape_model.py.
"""
import pytest
import torch

from megatron.core.transformer.moe import cape
from megatron.core.transformer.moe.cape import (
    CapeStageRouter,
    cape_out_of_pool_mass,
    cape_pool_reuse,
    cape_pools,
    cape_stage_layout,
)

S, B, L, E, SEG, P, K = 96, 3, 4, 16, 32, 8, 4


def _logits(seed=0, scale=2.0):
    torch.manual_seed(seed)
    return torch.randn(S, B, L, E) * scale


# ---------------------------------------------------------------------------------------------
# Pools (Eq. 1)
# ---------------------------------------------------------------------------------------------
def test_pool_shape_and_size():
    pool = cape_pools(_logits(), SEG, P, K, 0.75)
    assert pool.shape == (S // SEG, B, L, E) and pool.dtype == torch.bool
    assert (pool.sum(-1) == P).all()


def test_anchor_topk_always_in_pool():
    z = _logits()
    pool = cape_pools(z, SEG, P, K, 0.75)
    anchor_top = z[::SEG].topk(K, dim=-1).indices  # softmax is monotone: top-K of p = top-K of z
    assert pool.gather(-1, anchor_top).all()


def test_first_segment_is_anchor_top_p():
    z = _logits()
    pool = cape_pools(z, SEG, P, K, 0.75)
    want = torch.zeros(B, L, E, dtype=torch.bool).scatter_(-1, z[0].topk(P, dim=-1).indices, True)
    assert torch.equal(pool[0], want)


def test_matches_reference_loop():
    """Eq. (1) written out per (segment, sample, layer)."""
    z = _logits(seed=1)
    lam = 0.75
    pool = cape_pools(z, SEG, P, K, lam)
    p = torch.softmax(z, -1)
    for c in range(S // SEG):
        for b in range(B):
            for l in range(L):
                pa = p[c * SEG, b, l]
                if c == 0:
                    r = pa
                else:
                    r = (1 - lam) * pa + lam * p[(c - 1) * SEG : c * SEG, b, l].mean(0)
                chosen = set(pa.topk(K).indices.tolist())
                rest = r.clone()
                rest[list(chosen)] = -1.0
                chosen |= set(rest.topk(P - K).indices.tolist())
                assert set(pool[c, b, l].nonzero().flatten().tolist()) == chosen, (c, b, l)


def test_history_weight_zero_is_anchor_top_p():
    z = _logits(seed=2)
    pool = cape_pools(z, SEG, P, K, 0.0)
    want = torch.zeros_like(pool).scatter_(-1, z[::SEG].topk(P, dim=-1).indices, True)
    assert torch.equal(pool, want)


def test_history_changes_the_pool():
    z = _logits(seed=3)
    assert not torch.equal(cape_pools(z, SEG, P, K, 0.75)[1:], cape_pools(z, SEG, P, K, 0.0)[1:])


@pytest.mark.parametrize("c", [1, 2])
def test_pool_is_causal(c):
    """The pool of segment c depends only on tokens <= its anchor (position c * SEG)."""
    z = _logits(seed=4)
    pool = cape_pools(z, SEG, P, K, 0.75)
    z2 = z.clone()
    z2[c * SEG + 1 :] = torch.randn_like(z2[c * SEG + 1 :]) * 5  # everything after the anchor
    pool2 = cape_pools(z2, SEG, P, K, 0.75)
    assert torch.equal(pool[: c + 1], pool2[: c + 1])
    # ... and it does depend on the previous segment (the history term is live)
    z3 = z.clone()
    z3[(c - 1) * SEG + 1 : c * SEG] = torch.randn_like(z3[(c - 1) * SEG + 1 : c * SEG]) * 5
    assert not torch.equal(pool[c], cape_pools(z3, SEG, P, K, 0.75)[c])


def test_pool_has_no_gradient_and_keeps_input_graph():
    z = _logits().requires_grad_()
    pool = cape_pools(z, SEG, P, K, 0.75)
    assert not pool.requires_grad


def test_pool_argument_checks():
    z = _logits()
    with pytest.raises(ValueError, match="multiple of the segment size"):
        cape_pools(z[:-1], SEG, P, K, 0.75)
    with pytest.raises(ValueError, match="K"):
        cape_pools(z, SEG, P, P + 1, 0.75)
    with pytest.raises(ValueError, match="P"):
        cape_pools(z, SEG, E + 1, K, 0.75)


def test_bf16_logits():
    pool = cape_pools(_logits().to(torch.bfloat16), SEG, P, K, 0.75)
    assert (pool.sum(-1) == P).all()


# ---------------------------------------------------------------------------------------------
# Token routing inside the pool (Eq. 2): the stock top-k routing on the masked logits
# ---------------------------------------------------------------------------------------------
def test_topk_inside_pool_and_softmax_over_selected():
    from megatron.core.transformer.moe.moe_utils import topk_routing_with_score_function

    topk = 4
    z = _logits(seed=5)[:, :, 0]  # [S, B, E]
    pool = cape_pools(z.unsqueeze(2), SEG, P, K, 0.75)[:, :, 0]  # [Ns, B, E]
    rows = pool.unsqueeze(1).expand(-1, SEG, -1, -1).reshape(S * B, E)
    flat = z.reshape(S * B, E)
    masked = flat.masked_fill(~rows, cape._OUT_OF_POOL)
    probs, routing_map = topk_routing_with_score_function(
        masked, topk, use_pre_softmax=False, score_function="softmax"
    )
    assert (routing_map.sum(-1) == topk).all()
    assert not (routing_map & ~rows).any()  # never outside the pool
    # the selection is the top-k raw logits among the pool members
    want_idx = flat.masked_fill(~rows, float("-inf")).topk(topk, dim=-1).indices
    want_map = torch.zeros_like(routing_map).scatter_(-1, want_idx, True)
    assert torch.equal(routing_map, want_map)
    # weights = softmax over the selected raw logits only
    want_probs = torch.zeros_like(flat).scatter_(
        -1, want_idx, torch.softmax(flat.gather(-1, want_idx), -1)
    )
    assert torch.allclose(probs, want_probs, atol=1e-6)
    assert torch.allclose(probs.sum(-1), torch.ones(S * B), atol=1e-5)


def test_masked_logits_gradient_is_finite_and_zero_outside_pool():
    z = _logits(seed=6)[:, :, 0].reshape(S * B, E).requires_grad_()
    rows = torch.zeros(S * B, E, dtype=torch.bool)
    rows[:, :P] = True
    masked = z.masked_fill(~rows, cape._OUT_OF_POOL)
    (torch.softmax(masked, -1) * torch.randn(S * B, E)).sum().backward()
    assert torch.isfinite(z.grad).all()
    assert (z.grad[:, P:] == 0).all() and z.grad[:, :P].abs().sum() > 0


# ---------------------------------------------------------------------------------------------
# Statistics
# ---------------------------------------------------------------------------------------------
def test_pool_reuse():
    pool = torch.zeros(3, 1, 1, E, dtype=torch.bool)
    pool[0, ..., :8] = True
    pool[1, ..., 4:12] = True  # 4 of 8 kept
    pool[2, ..., 4:12] = True  # 8 of 8 kept
    assert cape_pool_reuse(pool).item() == pytest.approx(0.75)
    assert cape_pool_reuse(pool[:1]).item() == 0.0


def test_out_of_pool_mass():
    z = torch.zeros(SEG, 1, 1, E)  # uniform p = 1/E
    pool = torch.zeros(1, 1, 1, E, dtype=torch.bool)
    pool[..., :P] = True
    assert cape_out_of_pool_mass(z, pool, SEG).item() == pytest.approx(1 - P / E)


def test_stats_tracker_report_and_clear():
    t = cape.CapeStatsTracker()
    assert t.report(1) == ""
    t.record(torch.tensor(0.4), torch.tensor(0.2))
    t.record(torch.tensor(0.6), torch.tensor(0.4))
    s = t.report(1)
    assert "pool_reuse: 0.500" in s and "out_of_pool_mass: 0.300" in s
    assert t.report(2) == ""


# ---------------------------------------------------------------------------------------------
# Stage router and layout
# ---------------------------------------------------------------------------------------------
def test_stage_layout():
    n_dense, stages = cape_stage_layout([0] * 6 + [1] * 18, 2)
    assert n_dense == 6
    assert stages == [(6, list(range(7, 16))), (15, list(range(16, 25)))]
    assert cape_stage_layout([0] * 8 + [1] * 24, 2)[1][1][0] == 20  # paper: stage 2 reads h_20
    assert cape_stage_layout([0, 1, 1, 1], 1)[1] == [(1, [2, 3, 4])]
    with pytest.raises(ValueError, match="equal stages"):
        cape_stage_layout([0] * 5 + [1] * 19, 2)


def test_stage_router_shapes_dtype_and_grad():
    torch.manual_seed(0)
    r = CapeStageRouter(hidden=64, router_hidden=24, num_layers=3, num_experts=E,
                        params_dtype=torch.bfloat16)
    assert tuple(r.proj_weight.shape) == (24, 64) and tuple(r.heads_weight.shape) == (3 * E, 24)
    assert r.heads_weight.hyperball_head_split == (0, E)
    assert not hasattr(r.proj_weight, "use_muon")
    x = torch.randn(SEG, 2, 64, dtype=torch.bfloat16)
    z = r(x)
    assert z.shape == (SEG, 2, 3, E) and z.dtype == torch.float32
    z.sum().backward()
    for w in (r.norm_weight, r.proj_weight, r.heads_weight):
        assert w.grad is not None and torch.isfinite(w.grad.float()).all()
    assert r.heads_weight.grad.abs().sum() > 0


def test_stage_router_skip_muon():
    r = CapeStageRouter(hidden=64, router_hidden=24, num_layers=2, num_experts=E, skip_muon=True)
    assert r.proj_weight.use_muon is False and r.heads_weight.use_muon is False
    assert not hasattr(r.heads_weight, "hyperball_head_split")


def test_stage_router_is_per_token():
    """Logits of token t depend only on the hidden state of token t."""
    torch.manual_seed(0)
    r = CapeStageRouter(hidden=32, router_hidden=16, num_layers=2, num_experts=E)
    x = torch.randn(8, 2, 32)
    z = r(x)
    x2 = x.clone()
    x2[5] = torch.randn(2, 32)
    z2 = r(x2)
    keep = [0, 1, 2, 3, 4, 6, 7]
    assert torch.equal(z[keep], z2[keep]) and not torch.equal(z[5], z2[5])


def test_run_cape_stage_stashes_every_layer():
    cape.clear_cape_routing()
    torch.manual_seed(0)
    r = CapeStageRouter(hidden=32, router_hidden=16, num_layers=3, num_experts=E)
    logits, pool = cape.run_cape_stage(r, torch.randn(2 * SEG, 2, 32), [7, 8, 9], SEG, P, K, 0.75)
    assert cape.get_cape_routing(6) is None
    for i, n in enumerate((7, 8, 9)):
        lr = cape.get_cape_routing(n)
        assert torch.equal(lr.logits, logits[:, :, i]) and torch.equal(lr.pool, pool[:, :, i])
        assert lr.logits.requires_grad and lr.segment_size == SEG
    cape.clear_cape_routing()
    assert cape.get_cape_routing(7) is None


# ---------------------------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------------------------
def _cfg(**kw):
    from megatron.core.transformer.transformer_config import TransformerConfig

    base = dict(
        num_layers=5, hidden_size=64, num_attention_heads=4, num_moe_experts=E,
        moe_ffn_hidden_size=16, moe_shared_expert_intermediate_size=16, moe_router_topk=4,
        moe_router_load_balancing_type="global_aux_loss", moe_aux_loss_coeff=1e-2,
        moe_z_loss_coeff=1e-3, moe_layer_freq=[0, 1, 1, 1, 1], moe_cape=True,
        add_bias_linear=False, moe_token_dispatcher_type="alltoall",
    )
    base.update(kw)
    return TransformerConfig(**base)


def test_config_defaults_and_validation():
    cfg = _cfg()
    assert (cfg.moe_cape_segment_size, cfg.moe_cape_pool_size) == (32, 8)
    assert cfg.moe_cape_anchor_topk is None and cfg.moe_cape_history_weight == 0.75
    assert cfg.moe_cape_num_stages == 2 and cfg.moe_cape_router_hidden == 448
    for bad, match in (
        (dict(moe_layer_freq=[1, 1, 1, 1, 1]), "dense layers"),
        (dict(moe_layer_freq=[0, 1, 0, 1, 1]), "dense layers"),
        (dict(moe_layer_freq=1), "list moe_layer_freq"),
        (dict(moe_layer_freq=[0, 0, 1, 1, 1]), "equal stages"),
        (dict(moe_cape_pool_size=3), "moe_cape_pool_size"),
        (dict(moe_cape_pool_size=E + 1), "moe_cape_pool_size"),
        (dict(moe_cape_anchor_topk=9), "moe_cape_anchor_topk"),
        (dict(moe_cape_history_weight=1.5), "history_weight"),
        (dict(moe_chunk_size=16), "chunk routing"),
        (dict(moe_stepped=True), "moe_stepped"),
        (dict(moe_router_pre_softmax=True), "pre_softmax"),
        (dict(moe_router_fusion=True), "moe_router_fusion"),
        (dict(recompute_granularity="full", recompute_method="uniform", recompute_num_layers=1),
         "recompute"),
        (dict(moe_expert_capacity_factor=1.0), "dropless"),
        (dict(overlap_moe_expert_parallel_comm=True), "overlap_moe_expert_parallel_comm"),
    ):
        with pytest.raises(ValueError, match=match):
            _cfg(**bad)


# ---------------------------------------------------------------------------------------------
# Quantile Balancing (K3) mode: sigmoid scores, the bias picks the pools and the token top-k
# ---------------------------------------------------------------------------------------------
def _qb(seed=0, bias_scale=0.2):
    z = _logits(seed)
    torch.manual_seed(100 + seed)
    bias = torch.randn(L, E) * bias_scale
    pool, margin = cape_pools(z, SEG, P, K, 0.75, expert_bias=bias, return_margin=True)
    return z, bias, pool, margin


def test_qb_pool_matches_reference_loop():
    z, bias, pool, _ = _qb()
    s = torch.sigmoid(z).view(S // SEG, SEG, B, L, E)
    for c in range(S // SEG):
        for b in range(B):
            for l in range(L):
                a = s[c, 0, b, l]
                r = a if c == 0 else 0.25 * a + 0.75 * s[c - 1, :, b, l].mean(0)
                want = set((a + bias[l]).topk(K).indices.tolist())
                rest = (r + bias[l]).clone()
                rest[list(want)] = float("-inf")
                want |= set(rest.topk(P - K).indices.tolist())
                assert set(pool[c, b, l].nonzero().flatten().tolist()) == want


def test_qb_zero_bias_keeps_anchor_topk_and_size():
    z = _logits()
    pool, margin = cape_pools(
        z, SEG, P, K, 0.75, expert_bias=torch.zeros(L, E), return_margin=True
    )
    assert (pool.sum(-1) == P).all() and margin.shape == pool.shape
    assert pool.gather(-1, z[::SEG].topk(K, dim=-1).indices).all()  # sigmoid is monotone


def test_qb_pool_margin_is_the_membership_threshold():
    """An expert is in the pool iff its bias is above its pool margin. The best expert outside
    the pool sits exactly on its margin (bias == cut - score up to fp32 rounding): left out."""
    _, bias, pool, margin = _qb(bias_scale=0.3)
    clear = (bias - margin).abs() > 1e-6  # [Ns, B, L, E]
    assert clear.float().mean() > 0.9
    assert torch.equal((bias > margin)[clear], pool[clear])


def test_qb_pool_bias_pulls_an_expert_in():
    z = _logits()
    bias = torch.zeros(L, E)
    base = cape_pools(z, SEG, P, K, 0.75, expert_bias=bias)
    bias[:, 5] = 2.0  # above any sigmoid score gap
    pulled = cape_pools(z, SEG, P, K, 0.75, expert_bias=bias)
    assert not base[..., 5].all() and pulled[..., 5].all()


def test_qb_argument_checks():
    z = _logits()
    with pytest.raises(ValueError, match="expert_bias"):
        cape_pools(z, SEG, P, K, 0.75, return_margin=True)
    with pytest.raises(ValueError, match=r"must be \[4, 16\]"):
        cape_pools(z, SEG, P, K, 0.75, expert_bias=torch.zeros(E))
    with pytest.raises(ValueError, match="pool_size"):
        cape_pools(z, SEG, E, K, 0.75, expert_bias=torch.zeros(L, E), return_margin=True)


def _rows(x):  # [Ns, B, E] -> token rows [S * B, E]
    return x.unsqueeze(1).expand(-1, SEG, -1, -1).reshape(S * B, E)


@pytest.mark.parametrize("k", [4, 8])  # k = P: every pool member is selected
def test_qb_select_inside_pool_and_margin_property(k):
    z, bias, pool, margin = _qb(bias_scale=0.3)
    layer = 1
    logits = z[:, :, layer].reshape(S * B, E).clone().requires_grad_()
    pool_rows, margin_rows = _rows(pool[:, :, layer]), _rows(margin[:, :, layer])
    hist = torch.zeros(E, 200, dtype=torch.int32)
    bounds = torch.tensor([bias[layer].min() - 1.0, bias[layer].max() + 1.0])
    scores, idx = cape.cape_qb_select(
        logits, pool_rows, margin_rows, k, bias[layer], qb_histogram=hist, qb_bin_bounds=bounds
    )
    assert idx.shape == (S * B, k) and pool_rows.gather(1, idx).all()
    torch.testing.assert_close(scores, torch.sigmoid(logits))
    # reference selection
    want = (torch.sigmoid(logits.detach()) + bias[layer]).masked_fill(~pool_rows, float("-inf"))
    assert torch.equal(idx.sort(1).values, want.topk(k, 1).indices.sort(1).values)
    # selected <=> bias above the K3 margin (the property the quantile update relies on)
    selected = torch.zeros(S * B, E, dtype=torch.bool).scatter_(1, idx, True)
    if k < P:
        cut = want.topk(k + 1, 1).values[:, -1:]
    else:
        cut = torch.full((S * B, 1), float("-inf"))
    m = torch.maximum(cut - torch.sigmoid(logits.detach()), margin_rows)
    clear = (bias[layer] - m).abs() > 1e-6  # the first expert below a cut sits on its margin
    assert clear.float().mean() > 0.9
    assert torch.equal((bias[layer] > m)[clear], selected[clear])
    # one sample per (row, expert); the bin of each sample is the margin's bin
    assert (hist.sum(1) == S * B).all()
    lower, upper = bounds
    bins = ((m.clamp(lower, upper) - lower) * (200 / (upper - lower))).floor().long().clamp(0, 199)
    ref = torch.zeros(E, 200, dtype=torch.int32)
    for e in range(E):
        ref[e] = torch.bincount(bins[:, e], minlength=200).int()
    assert (hist - ref).abs().sum() <= 2 * 4  # a margin on a bin edge may round either way
    # gradient reaches the logits only through the scores
    scores.gather(1, idx).sum().backward()
    assert (logits.grad.ne(0) == selected).all()


def test_qb_select_count_mask_and_no_histogram():
    z, bias, pool, margin = _qb()
    logits = z[:, :, 0].reshape(S * B, E)
    pool_rows, margin_rows = _rows(pool[:, :, 0]), _rows(margin[:, :, 0])
    bounds = torch.tensor([-1.5, 1.5])
    hist = torch.zeros(E, 50, dtype=torch.int32)
    mask = torch.zeros(S * B, dtype=torch.bool)
    mask[::3] = True
    _, a = cape.cape_qb_select(logits, pool_rows, margin_rows, 4, bias[0], hist, bounds, mask)
    assert (hist.sum(1) == int(mask.sum())).all()
    _, b_ = cape.cape_qb_select(logits, pool_rows, margin_rows, 4, bias[0])
    assert torch.equal(a, b_)
    with pytest.raises(ValueError, match="qb_bin_bounds"):
        cape.cape_qb_select(logits, pool_rows, margin_rows, 4, bias[0], qb_histogram=hist)


def test_qb_bias_update_balances_the_load():
    """Skewed router (a few experts always score high): repeated K3 updates from the CAPE margin
    histogram bring the max/mean expert load toward 1 (the floor here is sampling noise: 1024
    pool decisions per batch). With the bias on the token top-k alone the load stays skewed
    (measured 8.4 max/mean at E = 64): the favoured experts fill every pool."""
    from megatron.core.transformer.moe.moe_utils import get_updated_expert_bias_with_quantile

    torch.manual_seed(0)
    e, k, p, kk, seg, s, b, bins = 32, 4, 8, 4, 32, 4096, 8, 1000
    skew = torch.zeros(e)
    skew[:6] = 2.5
    bias = torch.zeros(1, e)
    bounds = torch.tensor([-1.0, 1.0])
    loads = []
    for _ in range(9):
        z = torch.randn(s, b, 1, e) + skew
        pool, margin = cape_pools(z, seg, p, kk, 0.75, expert_bias=bias, return_margin=True)
        expand = lambda x: x.unsqueeze(1).expand(-1, seg, -1, -1).reshape(s * b, e)  # noqa: E731
        hist = torch.zeros(e, bins, dtype=torch.int32)
        _, idx = cape.cape_qb_select(
            z[:, :, 0].reshape(s * b, e), expand(pool[:, :, 0]), expand(margin[:, :, 0]),
            k, bias[0], hist, bounds,
        )
        counts = torch.bincount(idx.flatten(), minlength=e).float()
        loads.append((counts.max() / counts.mean()).item())
        new_bias, bounds = get_updated_expert_bias_with_quantile(hist, bounds, bias[0], k)
        bias = new_bias[None]
    print("cape QB max/mean per batch:", [f"{v:.2f}" for v in loads])
    assert loads[0] > 2.5 and max(loads[5:]) < 1.4


def test_qb_config_validation():
    qb = dict(
        moe_router_load_balancing_type="quantile_balancing",
        moe_router_quantile_balancing_estimation_scope="global_batch",
        moe_router_score_function="sigmoid", moe_aux_loss_coeff=0.0, moe_z_loss_coeff=None,
    )
    _cfg(**qb)
    for bad, match in (
        (dict(moe_router_score_function="softmax"), "sigmoid"),
        (dict(moe_router_quantile_balancing_estimation_scope="micro_batch"), "global_batch"),
        (dict(moe_cape_pool_size=E), "pool_size < num_moe_experts"),
    ):
        with pytest.raises(ValueError, match=match):
            _cfg(**{**qb, **bad})
    with pytest.raises(ValueError, match="softmax"):
        _cfg(moe_router_score_function="sigmoid")
