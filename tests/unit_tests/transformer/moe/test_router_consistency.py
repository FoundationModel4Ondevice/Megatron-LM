# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
"""StickyMoE routing-consistency loss (arXiv 2607.08780) — CPU tests (S1, baselines-2).

Runs on CPU (no TE): the pure functions, the config validation and a real TopKRouter with
global-batch Quantile Balancing (the token_qb router, unfused path) on a 1-rank gloo group:

    PYTHONPATH=<repo> python -m pytest tests/unit_tests/transformer/moe/test_router_consistency.py -q

The fused-router (TE --moe-router-fusion) path is in test_router_consistency_gpu.py.
"""
import tempfile

import pytest
import torch
import torch.distributed as dist

from megatron.core.transformer.moe import router_consistency as rc
from megatron.core.transformer.moe.moe_utils import (
    MoEAuxLossAutoScaler,
    compute_normalized_router_scores,
)

E = 8


# ---------------------------------------------------------------------------------------------
# Plain reference (the paper's public code, losses.py soft_consistency_loss, layout [B, T, E])
# ---------------------------------------------------------------------------------------------
def _ref_probs(logits_bte, score_function):
    if score_function == "softmax":
        return torch.softmax(logits_bte.float(), dim=-1)
    s = torch.sigmoid(logits_bte.float())
    return s / s.sum(-1, keepdim=True)


def _ref_loss_bte(logits_bte, score_function="sigmoid"):
    p = _ref_probs(logits_bte, score_function)
    diff = p[:, 1:] - p[:, :-1]
    return (diff ** 2).sum(-1).mean()


def _ref_switch_rate_bte(logits_bte):
    a = logits_bte.argmax(-1)
    return (a[:, 1:] != a[:, :-1]).float().mean().item()


# ---------------------------------------------------------------------------------------------
# Pure functions
# ---------------------------------------------------------------------------------------------
@pytest.mark.parametrize("score_function", ["sigmoid", "softmax", "sqrtsoftplus"])
def test_scores_bitwise_equal_moe_utils(score_function):
    x = torch.randn(5, 3, E) * 3
    assert torch.equal(
        rc.normalized_router_scores(x, score_function),
        compute_normalized_router_scores(x, score_function),
    )


@pytest.mark.parametrize("score_function", ["sigmoid", "softmax"])
def test_matches_reference_on_random_logits(score_function):
    torch.manual_seed(0)
    S, B = 11, 3
    bte = torch.randn(B, S, E) * 2
    ref = _ref_loss_bte(bte, score_function)
    sbe = bte.transpose(0, 1).contiguous()
    torch.testing.assert_close(rc.consistency_loss(sbe, score_function), ref)
    torch.testing.assert_close(rc.consistency_loss(bte, score_function, layout="bse"), ref)
    # the loss is not trivially zero on random logits
    assert ref > 1e-4


def test_differences_sequence_axis_not_batch_rows():
    """Batch rows differ, every sequence is constant over time -> loss 0 (and switch rate 0).
    Differencing the flattened [S*B] order (across rows) would give > 0."""
    torch.manual_seed(1)
    S, B = 9, 4
    rows = torch.randn(B, E) * 3  # distinct per batch row
    sbe = rows.unsqueeze(0).expand(S, B, E).contiguous()
    assert rc.consistency_loss(sbe) == 0
    st = rc.per_layer_consistency([sbe])[0]
    assert st["l_cons"] == 0 and st["switch_rate"] == 0 and st["num_pairs"] == (S - 1) * B
    # the wrong axis really is non-zero for this input (the test discriminates)
    flat = sbe.reshape(S * B, E)
    assert rc.consistency_loss(flat.unsqueeze(1)) > 1e-3
    assert rc.consistency_loss(sbe, layout="bse") > 1e-3


def test_padding_mask_drops_pairs_touching_padding():
    torch.manual_seed(2)
    S, B = 6, 2
    sbe = torch.randn(S, B, E)
    pm = torch.zeros(S, B, dtype=torch.bool)
    pm[4:, 1] = True  # row 1: tokens 4, 5 padded -> pairs (3,4), (4,5) dropped
    g = rc.normalized_router_scores(sbe, "sigmoid")
    d = (g[1:] - g[:-1]).pow(2).sum(-1)
    keep = torch.ones(S - 1, B, dtype=torch.bool)
    keep[3:, 1] = False
    ref = d[keep].mean()
    torch.testing.assert_close(rc.consistency_loss(sbe, padding_mask=pm), ref)
    # [B, S] mask with layout 'bse'
    torch.testing.assert_close(
        rc.consistency_loss(sbe.transpose(0, 1), padding_mask=pm.t(), layout="bse"), ref
    )
    assert rc.consistency_stats(sbe, padding_mask=pm)["num_pairs"] == int(keep.sum())


def test_per_layer_helper_and_switch_rate():
    torch.manual_seed(3)
    S, B = 16, 2
    layers = [torch.randn(B, S, E) for _ in range(3)]
    out = rc.per_layer_consistency(layers, layout="bse")
    assert [o["layer"] for o in out] == [0, 1, 2]
    for o, x in zip(out, layers):
        torch.testing.assert_close(
            torch.tensor(o["l_cons"]), _ref_loss_bte(x), rtol=1e-5, atol=1e-7
        )
        assert o["switch_rate"] == pytest.approx(_ref_switch_rate_bte(x))
        assert o["num_pairs"] == B * (S - 1)
    # mapping input keyed by layer number, sorted
    out_m = rc.per_layer_consistency({7: layers[1], 2: layers[0]}, layout="bse")
    assert [o["layer"] for o in out_m] == [2, 7]
    # hand-made: top-1 sequence 0,0,1,1 -> one switch in 3 pairs
    x = torch.full((4, 1, E), -5.0)
    x[0, 0, 0] = x[1, 0, 0] = 5.0
    x[2, 0, 1] = x[3, 0, 1] = 5.0
    assert rc.per_layer_consistency([x])[0]["switch_rate"] == pytest.approx(1 / 3)
    # expert_bias (score space) changes the actual top-1: a bias forcing expert 3 -> no switches
    bias = torch.zeros(E)
    bias[3] = 10.0
    st = rc.per_layer_consistency([x], expert_bias_per_layer=[bias])[0]
    assert st["switch_rate"] == 0.0
    # ... but L_cons is computed on the unbiased logits regardless
    assert st["l_cons"] == pytest.approx(rc.per_layer_consistency([x])[0]["l_cons"])


def test_count_moe_layers():
    assert rc.count_moe_layers([0] + [1] * 23, 24) == 23  # token_qb 1:23
    assert rc.count_moe_layers([0] * 6 + [1] * 18, 24) == 18
    assert rc.count_moe_layers(None, 4) == 4
    assert rc.count_moe_layers(2, 5) == 3
    with pytest.raises(TypeError):
        rc.count_moe_layers("[0]*1+[1]*23", 24)  # unparsed CLI string must not be miscounted


# ---------------------------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------------------------
def _cfg(**kw):
    from megatron.core.transformer.transformer_config import TransformerConfig

    base = dict(
        num_layers=3, hidden_size=16, num_attention_heads=4, num_moe_experts=E,
        moe_ffn_hidden_size=16, use_cpu_initialization=True, moe_router_topk=2,
        moe_router_dtype="fp32", add_bias_linear=False, moe_layer_freq=[0, 1, 1],
        moe_router_load_balancing_type="quantile_balancing",
        moe_router_quantile_balancing_estimation_scope="global_batch",
        moe_router_qb_num_bins=100, moe_aux_loss_coeff=0.0, moe_router_score_function="sigmoid",
    )
    base.update(kw)
    return TransformerConfig(**base)


def test_config_accepts_token_qb_full_speed_flags():
    """sticky_qb runs token_qb PRESET_SPEED=full: flex dispatcher + router fusion + EP overlap."""
    cfg = _cfg(moe_router_consistency_loss_coeff=0.1, moe_token_dispatcher_type="flex",
               moe_router_fusion=True)
    assert cfg.moe_router_consistency_loss_coeff == 0.1


def test_config_default_off_and_validation():
    assert _cfg().moe_router_consistency_loss_coeff == 0.0
    assert _cfg(moe_router_consistency_loss_coeff=0.1).moe_router_consistency_loss_coeff == 0.1
    with pytest.raises(ValueError, match="must be >= 0"):
        _cfg(moe_router_consistency_loss_coeff=-1.0)
    with pytest.raises(ValueError, match="hash routing"):
        _cfg(moe_router_consistency_loss_coeff=0.1, moe_num_hash_layers=1)


def test_metric_name_tracked_only_when_enabled():
    from megatron.training.training import _moe_loss_metric_names

    assert "consistency_loss" not in _moe_loss_metric_names(_cfg())
    assert "consistency_loss" in _moe_loss_metric_names(
        _cfg(moe_router_consistency_loss_coeff=0.1)
    )


# ---------------------------------------------------------------------------------------------
# TopKRouter (global-batch QB, unfused) on a 1-rank gloo group, CPU buffers
# ---------------------------------------------------------------------------------------------
@pytest.fixture
def cpu_model_parallel(monkeypatch):
    from megatron.core import parallel_state as ps
    from megatron.core.transformer.moe.moe_logging import destroy_moe_metrics_tracker

    # TopKRouter allocates its QB buffers on torch.cuda.current_device()
    monkeypatch.setattr(torch.cuda, "current_device", lambda: torch.device("cpu"))
    path = tempfile.mktemp()
    dist.init_process_group("gloo", init_method=f"file://{path}", rank=0, world_size=1)
    ps.initialize_model_parallel(1, 1)
    destroy_moe_metrics_tracker()
    MoEAuxLossAutoScaler.set_loss_scale(torch.tensor(1.0))
    yield
    destroy_moe_metrics_tracker()
    MoEAuxLossAutoScaler.main_loss_backward_scale = None
    ps.destroy_model_parallel()
    dist.destroy_process_group()


S_, B_, H_ = 13, 3, 16
NUM_MOE = 2  # moe_layer_freq [0, 1, 1]


def _router(coeff, weight=None, bias=None, **kw):
    from megatron.core.process_groups_config import ProcessGroupCollection
    from megatron.core.transformer.moe.router import TopKRouter

    r = TopKRouter(_cfg(moe_router_consistency_loss_coeff=coeff, **kw),
                   pg_collection=ProcessGroupCollection.use_mpu_process_groups())
    r.set_layer_number(2)
    if weight is not None:
        with torch.no_grad():
            r.weight.copy_(weight)
    if bias is not None:
        r.expert_bias.copy_(bias)
    return r.train()


def _run(router, x0, probe):
    x = x0.clone().requires_grad_(True)
    probs, rmap = router(x)
    (probs * probe).sum().backward()
    return probs.detach(), rmap, router.weight.grad.clone(), x.grad.clone()


def _setup(seed=0):
    g = torch.Generator().manual_seed(seed)
    w = torch.randn(E, H_, generator=g) * 0.5
    b = torch.randn(E, generator=g) * 0.05
    x0 = torch.randn(S_, B_, H_, generator=g)
    probe = torch.randn(S_ * B_, E, generator=g)
    return w, b, x0, probe


def test_router_coeff0_bitwise_identical_and_loss_not_built(cpu_model_parallel, monkeypatch):
    """coeff = 0 (default): consistency_loss is never called; outputs and grads are bitwise those
    of a router whose apply_consistency_loss is the identity (the pre-change code path)."""
    from megatron.core.transformer.moe import router as router_mod
    from megatron.core.transformer.moe.moe_logging import get_moe_metrics_tracker

    w, b, x0, probe = _setup()
    called = []
    monkeypatch.setattr(router_mod, "consistency_loss", lambda *a, **k: called.append(1))
    out0 = _run(_router(0.0, w, b), x0, probe)
    assert not called
    assert "consistency_loss" not in get_moe_metrics_tracker().metrics
    base = _router(0.0, w, b)
    monkeypatch.setattr(base, "apply_consistency_loss", lambda logits, *a, **k: logits)
    ref = _run(base, x0, probe)
    for a, c in zip(out0, ref):
        assert torch.equal(a, c)


def test_router_forward_unchanged_and_grad_equals_reference(cpu_model_parallel):
    """coeff > 0: probs / routing_map bitwise equal to coeff = 0 (routing and QB untouched);
    grad(coeff) - grad(0) == autograd of (coeff / num_moe_layers) * L_ref for the router weight
    AND the input hidden states (the loss reaches attention/embeddings)."""
    lam = 0.37
    w, b, x0, probe = _setup()
    p0, m0, gw0, gx0 = _run(_router(0.0, w, b), x0, probe)
    p1, m1, gw1, gx1 = _run(_router(lam, w, b), x0, probe)
    assert torch.equal(p0, p1) and torch.equal(m0, m1)

    wr = w.clone().requires_grad_(True)
    xr = x0.clone().requires_grad_(True)
    logits_bte = torch.einsum("sbh,eh->bse", xr.float(), wr)
    (lam / NUM_MOE * _ref_loss_bte(logits_bte)).backward()
    assert wr.grad.abs().sum() > 0 and xr.grad.abs().sum() > 0
    torch.testing.assert_close(gw1 - gw0, wr.grad, rtol=1e-4, atol=1e-6)
    torch.testing.assert_close(gx1 - gx0, xr.grad, rtol=1e-4, atol=1e-6)


def test_router_logs_unscaled_layer_loss(cpu_model_parallel):
    from megatron.core.transformer.moe.moe_logging import get_moe_metrics_tracker

    w, b, x0, _ = _setup(1)
    r = _router(0.5, w, b)
    r(x0)
    vals = get_moe_metrics_tracker().metrics["consistency_loss"].values
    assert vals.shape == (3,)  # num_layers slots, router is layer 2
    with torch.no_grad():
        ref = _ref_loss_bte(torch.einsum("sbh,eh->bse", x0, w))
    torch.testing.assert_close(vals[1], ref)
    assert vals[0] == 0 and vals[2] == 0


def test_router_no_loss_in_eval_or_no_grad(cpu_model_parallel, monkeypatch):
    from megatron.core.transformer.moe import router as router_mod

    w, b, x0, _ = _setup(2)
    called = []
    monkeypatch.setattr(router_mod, "consistency_loss", lambda *a, **k: called.append(1))
    r = _router(0.5, w, b)
    with torch.no_grad():
        r(x0)
    r.eval()
    r(x0)
    assert not called


def test_router_softmax_score_function(cpu_model_parallel):
    """Non-QB softmax router (aux loss off): grad delta matches the softmax reference."""
    lam = 0.2
    kw = dict(moe_router_load_balancing_type="none", moe_router_score_function="softmax",
              moe_router_quantile_balancing_estimation_scope=None, moe_router_qb_num_bins=None)
    w, _, x0, probe = _setup(4)
    _, _, gw0, gx0 = _run(_router(0.0, w, **kw), x0, probe)
    _, _, gw1, gx1 = _run(_router(lam, w, **kw), x0, probe)
    wr = w.clone().requires_grad_(True)
    xr = x0.clone().requires_grad_(True)
    (lam / NUM_MOE * _ref_loss_bte(torch.einsum("sbh,eh->bse", xr, wr), "softmax")).backward()
    torch.testing.assert_close(gw1 - gw0, wr.grad, rtol=1e-4, atol=1e-6)
    torch.testing.assert_close(gx1 - gx0, xr.grad, rtol=1e-4, atol=1e-6)
