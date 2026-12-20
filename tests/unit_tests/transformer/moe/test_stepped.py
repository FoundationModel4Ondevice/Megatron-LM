# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
import pytest
import torch

from megatron.core.transformer.moe.stepped import hard_mask_st, soft_topk


@pytest.mark.parametrize("shape", [(7, 64), (3, 5, 18, 64)])
def test_soft_topk_sum_and_range(shape):
    torch.manual_seed(0)
    lam = soft_topk(torch.randn(*shape), k=4)
    assert lam.shape == torch.Size(shape) and lam.dtype == torch.float32
    assert lam.min() >= 0 and lam.max() <= 1 + 1e-6
    assert torch.allclose(lam.sum(-1), torch.full(shape[:-1], 4.0), atol=1e-3)


def test_hard_mask_exactly_k_ones_with_ties():
    lam = torch.zeros(5, 64)  # all ties
    m = hard_mask_st(lam, 4)
    assert set(m.unique().tolist()) <= {0.0, 1.0}
    assert (m.sum(-1) == 4).all()
    assert torch.equal(m, hard_mask_st(lam, 4))  # deterministic


def test_hard_mask_st_gradient_equals_lambda_gradient():
    torch.manual_seed(0)
    x = torch.randn(6, 64, requires_grad=True)
    w = torch.randn(6, 64)
    (hard_mask_st(soft_topk(x, 4), 4) * w).sum().backward()
    g_st = x.grad.clone()
    x.grad = None
    (soft_topk(x, 4) * w).sum().backward()
    assert torch.allclose(g_st, x.grad) and g_st.abs().sum() > 0


def test_large_logits_finite_and_topk_agrees():
    torch.manual_seed(0)
    x = (torch.randn(32, 64) * 50).clamp(-50, 50).requires_grad_(True)
    lam = soft_topk(x, 4)
    assert torch.isfinite(lam).all()
    (lam * torch.randn_like(lam)).sum().backward()
    assert torch.isfinite(x.grad).all()
    assert torch.allclose(lam.sum(-1), torch.full((32,), 4.0), atol=1e-3)
    y = torch.randn(256, 64)
    lam = soft_topk(y, 4)
    assert torch.equal(lam.topk(4, -1).indices.sort(-1).values, y.topk(4, -1).indices.sort(-1).values)


def test_bf16_input_upcast():
    lam = soft_topk(torch.randn(4, 64, dtype=torch.bfloat16), 4)
    assert lam.dtype == torch.float32


def test_exact_matches_gradcheck_and_k1_softmax():
    torch.manual_seed(0)
    x = torch.randn(3, 8, dtype=torch.float32)
    assert torch.allclose(soft_topk(x, 1, eps=1.0), torch.softmax(x / 1.0, -1), atol=1e-4)
    # gradient of exact solution vs finite differences (fp64 not supported inside .float(); loose tol)
    x = torch.randn(2, 8, requires_grad=True)
    w = torch.randn(2, 8)
    (soft_topk(x, 3, eps=0.5) * w).sum().backward()
    num = torch.zeros_like(x)
    for i in range(2):
        for j in range(8):
            d = torch.zeros_like(x)
            d[i, j] = 1e-2
            num[i, j] = ((soft_topk(x + d, 3, eps=0.5) - soft_topk(x - d, 3, eps=0.5)) * w).sum() / 2e-2
    assert torch.allclose(x.grad, num, atol=2e-2)


def test_paper_literal_iterations_runs_and_differentiable():
    x = torch.randn(4, 64, requires_grad=True)
    lam = soft_topk(x, 4, exact=False)
    lam.sum().backward()
    assert torch.isfinite(lam).all() and torch.isfinite(x.grad).all()


# ---------------------------------------------------------------------------------------------
# D2 (CPU): generator, routing of one layer, ε, frozen fraction, config validation
# ---------------------------------------------------------------------------------------------
from megatron.core.transformer.moe.stepped import (  # noqa: E402
    SteppedMaskGenerator,
    compute_stepped_routing,
    stepped_eps,
    stepped_frozen_frac,
    stepped_layer_route,
)

SEG, L_MOE, NE, KK, HID = 16, 3, 8, 2, 12


def _gen(seed=0):
    torch.manual_seed(seed)
    return SteppedMaskGenerator(HID, L_MOE, NE, segment_size=SEG)


def test_generator_reads_only_first_token_of_each_segment():
    gen = _gen()
    assert tuple(gen.weight.shape) == (L_MOE * NE, HID)
    x = torch.randn(4 * SEG, 3, HID)
    y = x.clone()
    keep = torch.arange(0, 4 * SEG, SEG)
    mask = torch.ones(4 * SEG, dtype=torch.bool)
    mask[keep] = False
    y[mask] += torch.randn_like(y[mask])
    a, b = gen(x), gen(y)
    assert a.shape == (4, 3, L_MOE, NE) and a.dtype == torch.float32
    assert torch.equal(a, b)
    ref = (x[keep].double() @ gen.weight.double().t()).view(4, 3, L_MOE, NE)
    torch.testing.assert_close(a.double(), ref, rtol=1e-5, atol=1e-5)


def test_eps_relative_and_floor():
    logits = torch.randn(5, 2, L_MOE, NE) * 3
    torch.testing.assert_close(stepped_eps(logits, 0.1), logits.std() * 0.1)
    assert stepped_eps(torch.zeros(4, 4), 0.1).item() == pytest.approx(1e-4)
    assert not stepped_eps(logits.requires_grad_(), 0.1).requires_grad


def test_layer_route_probs_exactly_one_and_selection_from_lambda():
    """probs forward is exactly 1.0 on the selected experts and 0.0 elsewhere (bitwise), the
    routing map is the top-k of λ, each segment's rows are identical, and the backward is λ's."""
    torch.manual_seed(1)
    ns, b = 6, 3
    logits = (torch.randn(ns, b, L_MOE, NE) * 2).requires_grad_()
    r = compute_stepped_routing(logits, KK, 0.1, SEG)
    assert torch.equal(r.idx, r.lam.detach().topk(KK, -1).indices)
    for layer in range(L_MOE):
        probs, rmap, lam_tok, logits_seg = stepped_layer_route(r, layer, NE)
        n = ns * SEG * b
        assert probs.shape == rmap.shape == lam_tok.shape == (n, NE)
        assert logits_seg.shape == (ns * b, NE)
        assert rmap.dtype == torch.bool and rmap.sum(1).eq(KK).all()
        assert torch.equal(probs.detach(), rmap.float())  # exact 1.0 / 0.0
        # row s*B + b of token s = n*SEG + i carries segment n's selection
        sel = torch.zeros(ns, b, NE, dtype=torch.bool).scatter_(-1, r.idx[:, :, layer], True)
        tok = torch.arange(ns * SEG).repeat_interleave(b)
        bb = torch.arange(b).repeat(ns * SEG)
        assert torch.equal(rmap, sel[tok // SEG, bb])
    # straight-through: d(sum w * probs)/d logits == d(sum w * λ_tok)/d logits
    w = torch.randn(ns * SEG * b, NE)
    probs, _, lam_tok, _ = stepped_layer_route(r, 1, NE)
    g1 = torch.autograd.grad((w * probs).sum(), logits, retain_graph=True)[0]
    g2 = torch.autograd.grad((w * lam_tok).sum(), logits)[0]
    torch.testing.assert_close(g1, g2)
    assert g1[:, :, 1].abs().sum() > 0 and g1[:, :, 0].abs().sum() == 0


def test_hard_mask_st_left_to_right_is_not_exact_but_route_is():
    """The reason for hard + (λ - λ.detach()): (hard + λ) - λ is 0.99999994 for some λ."""
    lam = torch.rand(100000)
    hard = torch.ones_like(lam)
    assert not torch.equal(hard + lam - lam, hard)
    assert torch.equal(hard + (lam - lam), hard)


def test_routing_causal_indices():
    """Changing the generator input after position t keeps the selection of every segment
    containing a token <= t (ε changes with the batch std; the top-k of λ does not)."""
    gen = _gen(2)
    x = torch.randn(8 * SEG, 2, HID)
    base = compute_stepped_routing(gen(x), KK, 0.1, SEG)
    for t in (0, SEG - 1, SEG, 3 * SEG + 5, 8 * SEG - 2):
        y = x.clone()
        y[t + 1:] += 3 * torch.randn_like(y[t + 1:])
        r = compute_stepped_routing(gen(y), KK, 0.1, SEG)
        upto = t // SEG + 1
        assert torch.equal(r.idx[:upto], base.idx[:upto]), t


def test_frozen_frac():
    lam = torch.zeros(2, 3, NE)
    lam[..., :KK] = 1.0  # hard rows
    lam[0, 0, KK] = 0.5  # one soft row
    assert stepped_frozen_frac(lam, KK).item() == pytest.approx(5 / 6)


def _cfg(**kw):
    from megatron.core.transformer.transformer_config import TransformerConfig

    base = dict(
        num_layers=4, hidden_size=HID, num_attention_heads=4, num_moe_experts=NE,
        moe_ffn_hidden_size=16, moe_shared_expert_intermediate_size=16, moe_router_topk=KK,
        moe_router_load_balancing_type="global_aux_loss", moe_aux_loss_coeff=1e-2,
        moe_z_loss_coeff=1e-3, moe_layer_freq=[0, 1, 1, 1], moe_stepped=True,
        add_bias_linear=False, moe_token_dispatcher_type="alltoall",
    )
    base.update(kw)
    return TransformerConfig(**base)


def test_config_validation():
    cfg = _cfg()
    assert cfg.stepped_eps_rel == 0.1 and cfg.moe_stepped_segment_size == 16
    for bad, match in (
        (dict(moe_layer_freq=[1, 1, 1, 1]), "dense layers"),
        (dict(moe_layer_freq=[0, 1, 0, 1]), "dense layers"),
        (dict(moe_layer_freq=1), "list moe_layer_freq"),
        (dict(moe_chunk_size=16), "moe_chunk_size"),
        (dict(moe_router_load_balancing_type="aux_loss"), "not supported"),
        (dict(recompute_granularity="full", recompute_method="uniform", recompute_num_layers=1),
         "recompute"),
        (dict(moe_expert_capacity_factor=1.0), "dropless"),
    ):
        with pytest.raises(ValueError, match=match):
            _cfg(**bad)


def test_config_rejects_ep_overlap():
    """F4: the EP-overlap schedule skips the generator (TransformerBlock.forward)."""
    with pytest.raises(ValueError, match="overlap_moe_expert_parallel_comm is not supported"):
        _cfg(overlap_moe_expert_parallel_comm=True)


# ---------------------------------------------------------------------------------------------
# D2 fix round 1: per-layer MuonH blocks, routed scale
# ---------------------------------------------------------------------------------------------
def test_generator_muonh_split_per_moe_layer():
    """MuonH sees the generator as L_moe blocks of [E, H] (like the per-layer router gates);
    with skip-muon it is excluded from Muon and carries no split tag."""
    gen = SteppedMaskGenerator(HID, L_MOE, NE, segment_size=SEG)
    assert gen.weight.hyperball_head_split == (0, NE)
    assert getattr(gen.weight, "use_muon", True) is True
    gen2 = SteppedMaskGenerator(HID, L_MOE, NE, segment_size=SEG, skip_muon=True)
    assert gen2.weight.use_muon is False and not hasattr(gen2.weight, "hyperball_head_split")


@pytest.mark.parametrize("scale", [1.0, 0.25])
def test_layer_route_routed_scale(scale):
    """probs forward = routed_scale exactly on the selected experts (0 elsewhere); backward =
    routed_scale x grad of λ."""
    torch.manual_seed(3)
    logits = (torch.randn(4, 2, L_MOE, NE) * 2).requires_grad_()
    r = compute_stepped_routing(logits, KK, 0.1, SEG)
    probs, rmap, lam_tok, _ = stepped_layer_route(r, 0, NE, routed_scale=scale)
    assert torch.equal(probs.detach(), rmap.float() * scale)
    w = torch.randn_like(probs)
    g1 = torch.autograd.grad((w * probs).sum(), logits, retain_graph=True)[0]
    g2 = torch.autograd.grad((w * lam_tok).sum(), logits)[0]
    torch.testing.assert_close(g1, scale * g2)
