# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
"""Block-wise Expert Selection loss (megatron/core/transformer/moe/bles.py).

Pure-function tests run on CPU; the router tests need CUDA (TopKRouter allocates CUDA buffers).
"""
import pytest
import torch

from megatron.core.transformer.moe.bles import bles_loss, expert_replacement_ratio

needs_cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")


def _reference(logits, k, tau):
    """Direct transcription of CoSMoEs Eq. 2-7 with Python loops. logits [T, B, E]."""
    T, B, E = logits.shape
    w = torch.softmax(tau * logits.double(), -1)
    sel = [[set(w[t, b].topk(k).indices.tolist()) for b in range(B)] for t in range(T)]
    H = 0
    L = 0.0
    for b in range(B):
        for t in range(T - 1):
            for e in range(E):
                H += abs(int(e in sel[t + 1][b]) - int(e in sel[t][b]))
                L += abs(w[t + 1, b, e].item() - w[t, b, e].item())
    h_norm = (H / 2) / (B * k * (T - 1))
    l_norm = L / (B * T)
    return h_norm * l_norm, h_norm, l_norm


@pytest.mark.parametrize("tau", [1.0, 0.5, 3.0])
def test_matches_paper_equations(tau):
    torch.manual_seed(0)
    logits = torch.randn(9, 3, 8) * 2
    loss, h, l = bles_loss(logits, 2, tau)
    ref_loss, ref_h, ref_l = _reference(logits, 2, tau)
    assert h.item() == pytest.approx(ref_h, abs=1e-6)
    assert l.item() == pytest.approx(ref_l, rel=1e-5)
    assert loss.item() == pytest.approx(ref_loss, rel=1e-5)


def test_constant_routing_gives_zero_and_disjoint_alternation_gives_one():
    row = torch.tensor([5.0, 4.0, 0.0, 0.0, 0.0, 0.0])
    same = row.expand(7, 2, 6).clone()
    loss, h, l = bles_loss(same, 2)
    assert loss.item() == 0.0 and h.item() == 0.0 and l.item() == 0.0
    alt = torch.stack([row if t % 2 == 0 else row.flip(0) for t in range(8)])[:, None, :]
    loss, h, l = bles_loss(alt, 2)
    assert h.item() == pytest.approx(1.0)  # every slot replaced at every step
    assert loss.item() > 0


def test_gradient_flows_through_soft_term_only_and_reduces_changes():
    torch.manual_seed(1)
    logits = (torch.randn(16, 2, 8) * 2).requires_grad_()
    loss, h, l = bles_loss(logits, 2)
    assert not h.requires_grad and not l.requires_grad
    (g,) = torch.autograd.grad(loss, logits)
    assert torch.isfinite(g).all() and g.abs().sum() > 0
    # d loss = h_norm * d l_norm exactly (h_norm is a constant factor).
    w = torch.softmax(logits.float(), -1)
    l_only = (w[1:] - w[:-1]).abs().sum() / (2 * 16)
    (g_l,) = torch.autograd.grad(l_only, logits)
    assert torch.allclose(g, h * g_l, atol=1e-7)
    # A gradient step lowers the soft change.
    stepped = (logits - 50.0 * g).detach()
    assert bles_loss(stepped, 2)[2] < l


def test_short_sequence_and_dtype():
    loss, h, l = bles_loss(torch.randn(1, 2, 8, requires_grad=True), 2)
    assert loss.item() == 0.0 and loss.requires_grad
    loss, _, _ = bles_loss(torch.randn(6, 2, 8, dtype=torch.bfloat16), 2)
    assert loss.dtype == torch.float32 and torch.isfinite(loss)


def test_expert_replacement_ratio_matches_h_norm():
    torch.manual_seed(2)
    logits = torch.randn(12, 3, 8)
    sel = torch.zeros(12, 3, 8, dtype=torch.bool).scatter_(-1, logits.topk(2, -1).indices, True)
    assert expert_replacement_ratio(sel).item() == pytest.approx(bles_loss(logits, 2)[1].item())
    assert expert_replacement_ratio(sel[:1]).item() == 0.0


def test_config_validation():
    from megatron.core.transformer.transformer_config import TransformerConfig

    base = dict(
        num_layers=2, hidden_size=32, num_attention_heads=4, use_cpu_initialization=True,
        num_moe_experts=8, moe_ffn_hidden_size=16, moe_router_topk=2, add_bias_linear=False,
    )
    cfg = TransformerConfig(**base, moe_bles_loss_coeff=0.1)
    assert cfg.moe_bles_temperature == 1.0
    assert TransformerConfig(**base).moe_bles_loss_coeff is None
    for bad in (
        dict(moe_bles_loss_coeff=0.0),
        dict(moe_bles_loss_coeff=0.1, moe_bles_temperature=0.0),
        dict(moe_bles_loss_coeff=0.1, moe_router_score_function="sigmoid"),
    ):
        with pytest.raises(ValueError, match="BlES"):
            TransformerConfig(**base, **bad)


# ---------------------------------------------------------------------------------------------
# Router integration (GPU)
# ---------------------------------------------------------------------------------------------
@pytest.fixture
def model_parallel():
    from megatron.core.transformer.moe.moe_logging import (
        get_expert_load_tracker,
        get_moe_metrics_tracker,
    )
    from megatron.core.transformer.moe.moe_utils import MoEAuxLossAutoScaler
    from megatron.training.initialize import _set_random_seed
    from tests.unit_tests.test_utilities import Utils

    Utils.initialize_model_parallel(1, 1)
    _set_random_seed(seed_=123, data_parallel_random_init=False)
    get_moe_metrics_tracker().clear()
    yield
    get_moe_metrics_tracker().clear()
    get_expert_load_tracker().clear()
    MoEAuxLossAutoScaler.main_loss_backward_scale = None
    Utils.destroy_model_parallel()


def _router(**kw):
    from megatron.core.transformer.moe.router import TopKRouter
    from megatron.core.transformer.transformer_config import TransformerConfig

    cfg = TransformerConfig(
        num_layers=2, hidden_size=32, num_attention_heads=4, use_cpu_initialization=True,
        num_moe_experts=8, moe_ffn_hidden_size=16, moe_router_topk=2, add_bias_linear=False,
        moe_router_load_balancing_type="none", moe_router_dtype="fp32",
        moe_token_dispatcher_type="alltoall", **kw,
    )
    from megatron.core.transformer.moe.moe_utils import get_default_pg_collection

    router = TopKRouter(config=cfg, pg_collection=get_default_pg_collection()).cuda().train()
    router.set_layer_number(1)
    return router


@needs_cuda
def test_router_attaches_bles_gradient_and_logs(model_parallel):
    from megatron.core.transformer.moe.moe_logging import get_moe_metrics_tracker
    from megatron.core.transformer.moe.moe_utils import MoEAuxLossAutoScaler

    torch.manual_seed(0)
    x = torch.randn(24, 2, 32, device="cuda")
    grads = {}
    for coeff in (None, 0.5):
        get_moe_metrics_tracker().clear()
        MoEAuxLossAutoScaler.main_loss_backward_scale = None
        router = _router(**({} if coeff is None else {"moe_bles_loss_coeff": coeff}))
        with torch.no_grad():
            router.weight.copy_(torch.randn_like(router.weight) * 0.5)
        if coeff is None:
            weight0 = router.weight.detach().clone()
        else:
            with torch.no_grad():
                router.weight.copy_(weight0)
        probs, _ = router(x)
        (probs.sum() * 0.0).backward()  # main loss has no gradient: only attached losses remain
        grads[coeff] = router.weight.grad.clone()
        metrics = get_moe_metrics_tracker().metrics
        if coeff is None:
            assert "bles_loss" not in metrics
        else:
            logits = torch.nn.functional.linear(x.float(), weight0.float())
            want_loss, want_h, _ = bles_loss(logits, 2)
            assert metrics["bles_loss"].values[0].item() == pytest.approx(want_loss.item(), rel=1e-4)
            assert metrics["expert_replacement"].values[0].item() == pytest.approx(want_h.item())
            (want_g,) = torch.autograd.grad(
                bles_loss(torch.nn.functional.linear(x.float(), w := weight0.float().requires_grad_()), 2)[0] * coeff,
                w,
            )
            assert torch.allclose(grads[coeff].float(), want_g, atol=1e-6, rtol=1e-4)
    assert grads[None].abs().sum() == 0


@needs_cuda
def test_router_bles_off_in_eval_and_same_routing(model_parallel):
    from megatron.core.transformer.moe.moe_logging import get_moe_metrics_tracker

    torch.manual_seed(0)
    x = torch.randn(16, 2, 32, device="cuda")
    router = _router(moe_bles_loss_coeff=0.5)
    probs_train, map_train = router(x)
    get_moe_metrics_tracker().clear()
    router.eval()
    with torch.no_grad():
        probs_eval, map_eval = router(x)
    m = get_moe_metrics_tracker().metrics  # clear() keeps entries zeroed: eval must add nothing
    assert "bles_loss" not in m or bool(m["bles_loss"].values.abs().sum() == 0)
    assert torch.equal(map_train, map_eval) and torch.allclose(probs_train, probs_eval)
