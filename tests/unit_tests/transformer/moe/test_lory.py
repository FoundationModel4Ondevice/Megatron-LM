# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
"""Lory (arXiv 2405.03133 §3.1, Algorithm 1): LoryMLP, causal segment routing, merged SwiGLU.

CPU tests (no process groups) except ``test_memory`` and ``test_lory_gpt_model_gpu`` (CUDA).
"""

import math
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

from megatron.core.transformer.moe.lory import (
    LoryMLP,
    lory_merged_swiglu,
    lory_prompt_routing,
    lory_prompt_routing_active,
    lory_prompt_routing_weights,
    lory_merged_swiglu_reference,
    lory_segment_routing,
    segments_unview,
    segments_view,
)

H, FFN, E, T = 16, 12, 4, 8


def _cfg(**kw):
    from megatron.core.transformer.transformer_config import TransformerConfig

    base = dict(
        num_layers=4,
        hidden_size=H,
        num_attention_heads=4,
        num_moe_experts=E,
        moe_ffn_hidden_size=FFN,
        moe_shared_expert_intermediate_size=8,
        moe_layer_freq=[0, 1, 1, 1],
        moe_router_load_balancing_type="none",
        moe_lory=True,
        moe_lory_segment_size=T,
        add_bias_linear=False,
        gated_linear_unit=True,
        activation_func=F.silu,
        use_cpu_initialization=True,
    )
    base.update(kw)
    return TransformerConfig(**base)


def _lory(cfg=None, dtype=torch.float64, merge_chunk=3):
    torch.manual_seed(0)
    m = LoryMLP(cfg or _cfg(), merge_chunk=merge_chunk).to(dtype)
    with torch.no_grad():  # larger router weights so the merge weights are far from uniform
        m.router.weight.mul_(8.0)
    return m


# ---------------------------------------------------------------------------------------------
# Merge
# ---------------------------------------------------------------------------------------------
@pytest.mark.parametrize("merge_chunk", [1, 3, 64])
def test_merge_matches_loop(merge_chunk):
    """The chunked einsum merge (merge recomputed in backward) equals a Python loop over segments
    that merges with einsum and runs plain autograd: output and every gradient."""
    torch.manual_seed(1)
    M = 7
    x = torch.randn(M, T, H, dtype=torch.float64, requires_grad=True)
    p = torch.softmax(torch.randn(M, E, dtype=torch.float64) * 3, -1).requires_grad_()
    w1 = (torch.randn(E * 2 * FFN, H, dtype=torch.float64) / math.sqrt(H)).requires_grad_()
    w2 = (torch.randn(E * H, FFN, dtype=torch.float64) / math.sqrt(FFN)).requires_grad_()
    gy = torch.randn(M, T, H, dtype=torch.float64)

    y = lory_merged_swiglu(x, p, w1, w2, E, merge_chunk)
    (y * gy).sum().backward()
    got = [t.grad.clone() for t in (x, p, w1, w2)]
    for t in (x, p, w1, w2):
        t.grad = None
    y_ref = lory_merged_swiglu_reference(x, p, w1, w2, E)
    (y_ref * gy).sum().backward()
    ref = [t.grad for t in (x, p, w1, w2)]

    torch.testing.assert_close(y, y_ref, rtol=1e-10, atol=1e-10)
    for name, g, r in zip(("x", "probs", "w1", "w2"), got, ref):
        assert r.abs().sum() > 0, name
        torch.testing.assert_close(g, r, rtol=1e-9, atol=1e-10, msg=lambda m: f"{name}: {m}")


def test_merge_gradcheck():
    torch.manual_seed(2)
    M, t, h, f, e = 3, 2, 3, 2, 3
    x = torch.randn(M, t, h, dtype=torch.float64, requires_grad=True)
    p = torch.softmax(torch.randn(M, e, dtype=torch.float64), -1).requires_grad_()
    w1 = torch.randn(e * 2 * f, h, dtype=torch.float64, requires_grad=True)
    w2 = torch.randn(e * h, f, dtype=torch.float64, requires_grad=True)
    assert torch.autograd.gradcheck(
        lambda *a: lory_merged_swiglu(*a, e, 2), (x, p, w1, w2), eps=1e-6, atol=1e-6
    )


def test_merge_bf16_close_to_fp64():
    """bf16 (the run's dtype): merged weights in bf16 with fp32 GEMM accumulation, SwiGLU in fp32;
    output and gradients stay within bf16 error of the fp64 reference."""
    torch.manual_seed(7)
    M = 6
    t64 = [
        torch.randn(M, T, H, dtype=torch.float64),
        torch.softmax(torch.randn(M, E, dtype=torch.float64) * 2, -1),
        torch.randn(E * 2 * FFN, H, dtype=torch.float64) / math.sqrt(H),
        torch.randn(E * H, FFN, dtype=torch.float64) / math.sqrt(FFN),
    ]
    gy = torch.randn(M, T, H, dtype=torch.float64)
    a64 = [t.clone().requires_grad_() for t in t64]
    y64 = lory_merged_swiglu_reference(*a64, E)
    (y64 * gy).sum().backward()
    a16 = [t.to(torch.bfloat16).requires_grad_() for t in t64]
    a16[1] = t64[1].float().requires_grad_()  # routing weights are fp32 (cast inside)
    y16 = lory_merged_swiglu(*a16, E, 4)
    assert y16.dtype == torch.bfloat16
    (y16.double() * gy).sum().backward()

    def rel(a, b):
        return ((a.double() - b).norm() / b.norm()).item()

    assert rel(y16, y64) < 2e-2
    for name, a, b in zip(("x", "probs", "w1", "w2"), a16, a64):
        assert rel(a.grad, b.grad) < 3e-2, name


@pytest.mark.parametrize("spread", [1e-1, 1e-2])
def test_router_grad_near_identical_experts_bf16(spread):
    """E2's starting point: every expert = one dense FFN + a small perturbation, weights in bf16.
    The router gradient (softmax backward keeps only <dW, W_e - W̄>) must stay accurate: compare
    the bf16 layer with exact fp64 math on the same bf16-quantized weights. (Rounding the
    routing gradient to bf16 gave 40% error at spread 1e-2; it is now accumulated in fp32.)"""
    torch.manual_seed(8)
    S, B, h, f, e, t = 64, 2, 64, 96, 16, 16
    d1 = torch.randn(2 * f, h, dtype=torch.float64) / math.sqrt(h)
    d2 = torch.randn(h, f, dtype=torch.float64) / math.sqrt(f)
    w1 = (d1[None] + spread * d1.std() * torch.randn(e, 2 * f, h, dtype=torch.float64))
    w2 = (d2[None] + spread * d2.std() * torch.randn(e, h, f, dtype=torch.float64))
    w1 = w1.reshape(e * 2 * f, h).to(torch.bfloat16)
    w2 = w2.reshape(e * h, f).to(torch.bfloat16)
    R = torch.randn(e, h, dtype=torch.float64) / math.sqrt(h)
    x = torch.randn(S, B, h, dtype=torch.float64)
    gy = torch.randn(S, B, h, dtype=torch.float64)

    def router_grad(dt, fn):
        r = R.detach().to(dt).clone().requires_grad_()
        xx = x.to(dt)
        p = lory_segment_routing(xx, r, t).reshape(-1, e)
        y = fn(segments_view(xx, t), p, w1.to(dt), w2.to(dt), e)
        (segments_unview(y, S, B).double() * gy).sum().backward()
        return r.grad.double()

    g_ref = router_grad(torch.float64, lory_merged_swiglu_reference)
    g = router_grad(torch.bfloat16, lambda *a: lory_merged_swiglu(*a, merge_chunk=4))
    assert ((g - g_ref).norm() / g_ref.norm()).item() < 2e-2


def test_routing_grad_is_fp32():
    x = torch.randn(2, T, H, dtype=torch.bfloat16)
    p = torch.softmax(torch.randn(2, E), -1).requires_grad_()
    w1 = torch.randn(E * 2 * FFN, H, dtype=torch.bfloat16)
    w2 = torch.randn(E * H, FFN, dtype=torch.bfloat16)
    lory_merged_swiglu(x, p, w1, w2, E).float().sum().backward()
    assert p.grad.dtype == torch.float32 and p.grad.abs().sum() > 0


def test_layer_matches_algorithm1_loop():
    """LoryMLP.routed == explicit Algorithm 1 per (sample, segment): merge with softmax(R(mean of
    the previous segment)), segment 0 with its own mean; then SwiGLU with the merged weights."""
    m = _lory()
    S, B = 4 * T, 3
    x = torch.randn(S, B, H, dtype=torch.float64)
    y = m.routed(x)
    w1 = m.experts.linear_fc1.weight.detach().view(E, 2 * FFN, H)
    w2 = m.experts.linear_fc2.weight.detach().view(E, H, FFN)
    R = m.router.weight.detach()
    for b in range(B):
        for k in range(S // T):
            src = x[(k - 1) * T : k * T, b] if k > 0 else x[:T, b]
            e = torch.softmax(R @ src.mean(0), -1)
            W1 = torch.einsum('e,eoi->oi', e, w1)
            W2 = torch.einsum('e,eoi->oi', e, w2)
            seg = x[k * T : (k + 1) * T, b]
            g, u = (seg @ W1.t()).chunk(2, -1)
            torch.testing.assert_close(y[k * T : (k + 1) * T, b], (F.silu(g) * u) @ W2.t())


def test_segments_view_roundtrip():
    x = torch.randn(3 * T, 2, H)
    xs = segments_view(x, T)
    assert xs.shape == (2 * 3, T, H)
    assert torch.equal(xs[1 * 3 + 2], x[2 * T : 3 * T, 1])  # sample 1, segment 2
    assert torch.equal(segments_unview(xs, 3 * T, 2), x)


# ---------------------------------------------------------------------------------------------
# Inference prompt routing (App. G.2)
# ---------------------------------------------------------------------------------------------
def test_prompt_routing_matches_manual():
    """Inside lory_prompt_routing: per sample, merge with softmax(R(mean of the first P_b rows)) and
    apply that one merged SwiGLU to every position (any S, not a multiple of T)."""
    m = _lory()
    S, B = 2 * T + 3, 3
    lens = [1, T + 2, S]
    torch.manual_seed(7)
    x = torch.randn(S, B, H, dtype=torch.float64)
    with lory_prompt_routing(lens):
        assert lory_prompt_routing_active()
        y = m.routed(x)
    assert not lory_prompt_routing_active()
    w1 = m.experts.linear_fc1.weight.detach().view(E, 2 * FFN, H)
    w2 = m.experts.linear_fc2.weight.detach().view(E, H, FFN)
    R = m.router.weight.detach()
    for b, P in enumerate(lens):
        e = torch.softmax(R @ x[:P, b].mean(0), -1)
        W1 = torch.einsum('e,eoi->oi', e, w1)
        W2 = torch.einsum('e,eoi->oi', e, w2)
        g, u = (x[:, b] @ W1.t()).chunk(2, -1)
        torch.testing.assert_close(y[:, b], (F.silu(g) * u) @ W2.t())


def test_prompt_routing_ignores_continuation_and_padding():
    """Positions >= P never change the routing: perturbing them, or appending padding rows, leaves
    every output at positions < P unchanged (and the first P outputs equal the prompt-only row);
    a change inside the prompt does change all outputs. Full layer incl. the shared expert."""
    cfg = _cfg()
    m = _lory(cfg)
    S, B, P = 3 * T, 2, T + 3
    torch.manual_seed(8)
    x = torch.randn(S, B, H, dtype=torch.float64)
    with lory_prompt_routing([P, P]):
        y = m(x)[0]
        x2 = x.clone()
        x2[P:] += torch.randn_like(x2[P:]) * 5
        y2 = m(x2)[0]
        assert torch.equal(y2[:P], y[:P])
        xp = torch.cat([x, torch.randn(T + 5, B, H, dtype=torch.float64)])  # extra padding rows
        torch.testing.assert_close(m(xp)[0][:S], y, rtol=0, atol=1e-12)
    with lory_prompt_routing([P]):
        torch.testing.assert_close(m(x[:P, :1])[0], y[:P, :1], rtol=0, atol=1e-12)
    with lory_prompt_routing([P, P]):
        x3 = x.clone()
        x3[P - 1] += 5.0
        y3 = m(x3)[0]
        assert not torch.allclose(y3[0], y[0]) and not torch.allclose(y3[-1], y[-1])


def test_prompt_routing_restores_state_and_validates():
    m = _lory()
    x = torch.randn(2 * T, 2, H, dtype=torch.float64)
    ref = m(x)[0]
    with pytest.raises(RuntimeError):
        with lory_prompt_routing([3, 3]):
            raise RuntimeError("boom")
    assert not lory_prompt_routing_active()
    assert torch.equal(m(x)[0], ref)  # back to segment routing
    R = m.router.weight.detach()
    with pytest.raises(ValueError, match="prompt lengths"):
        lory_prompt_routing_weights(x, R, torch.tensor([3]))
    with pytest.raises(ValueError, match="outside"):
        lory_prompt_routing_weights(x, R, torch.tensor([0, 3]))
    with pytest.raises(ValueError, match="outside"):
        lory_prompt_routing_weights(x, R, torch.tensor([2 * T + 1, 3]))
    assert lory_prompt_routing_weights(x.float(), R.float(), torch.tensor([1, 2])).dtype == torch.float32


def test_prompt_routing_full_prompt_equals_whole_mean_bf16():
    """bf16 activations: routing math stays fp32."""
    m = _lory(dtype=torch.bfloat16)
    x = torch.randn(T, 1, H, dtype=torch.bfloat16)
    e = lory_prompt_routing_weights(x, m.router.weight, torch.tensor([T]))
    assert e.dtype == torch.float32
    ref = torch.softmax(m.router.weight.float() @ x[:, 0].float().mean(0), -1)
    torch.testing.assert_close(e[0], ref)


# ---------------------------------------------------------------------------------------------
# Routing / causality
# ---------------------------------------------------------------------------------------------
def test_routing_first_segment_stop_grad():
    """Segment 0's merge weights carry no gradient to the router (Algorithm 1 stop_grad); the
    others do; the router still gets gradient overall."""
    torch.manual_seed(3)
    x = torch.randn(3 * T, 2, H, dtype=torch.float64)
    R = torch.randn(E, H, dtype=torch.float64, requires_grad=True)
    e = lory_segment_routing(x, R, T)
    assert e.shape == (2, 3, E) and e.dtype == torch.float64
    torch.testing.assert_close(e.sum(-1), torch.ones(2, 3, dtype=torch.float64))
    (g0,) = torch.autograd.grad(e[:, 0].pow(2).sum(), R, allow_unused=True, retain_graph=True)
    assert g0 is None or g0.abs().sum() == 0
    (g1,) = torch.autograd.grad(e[:, 1].pow(2).sum(), R)
    assert g1.abs().sum() > 0
    # Segment 1 is routed by segment 0, which is also the value segment 0 uses for itself.
    torch.testing.assert_close(e[:, 0], e[:, 1])


def test_routing_fp32_for_bf16_input():
    x = torch.randn(2 * T, 1, H, dtype=torch.bfloat16)
    R = torch.randn(E, H, dtype=torch.bfloat16)
    assert lory_segment_routing(x, R, T).dtype == torch.float32


def test_lory_causal():
    """For segments k >= 1 the output at position t depends only on inputs at positions <= t:
    perturbing positions > t (mid-segment, any later segment) leaves outputs <= t unchanged, in
    every sample; samples are independent. Segment 0 is the paper's documented exception: its
    merge weights come from its own mean, so a later token of segment 0 changes earlier outputs."""
    m = _lory()
    S, B = 5 * T, 2
    torch.manual_seed(4)
    x = torch.randn(S, B, H, dtype=torch.float64)
    y = m(x)[0]
    for t in (T, T + 3, 2 * T - 1, 3 * T + 5, S - 2):  # all in segments >= 1
        x2 = x.clone()
        x2[t + 1 :] += torch.randn_like(x2[t + 1 :]) * 5
        y2 = m(x2)[0]
        assert torch.equal(y2[: t + 1], y[: t + 1]), t
        assert not torch.allclose(y2[t + 1 :], y[t + 1 :])
    # Sample independence.
    x3 = x.clone()
    x3[:, 1] += 3.0
    y3 = m(x3)[0]
    assert torch.equal(y3[:, 0], y[:, 0]) and not torch.allclose(y3[:, 1], y[:, 1])
    # Documented exception (paper): segment 0 routes on its own mean.
    x4 = x.clone()
    x4[T - 1] += 5.0
    assert not torch.allclose(m(x4)[0][0], y[0])


def test_backward_reaches_all_params_and_input():
    m = _lory()
    x = torch.randn(3 * T, 2, H, dtype=torch.float64, requires_grad=True)
    m(x)[0].pow(2).mean().backward()
    for name, p in m.named_parameters():
        assert p.grad is not None and p.grad.abs().sum() > 0, name
    assert x.grad.abs().sum() > 0


def test_sequence_not_multiple_of_segment_raises():
    m = _lory()
    with pytest.raises(ValueError, match="multiple of the segment"):
        m(torch.randn(T + 1, 1, H, dtype=torch.float64))


# ---------------------------------------------------------------------------------------------
# Parameters: layout, names, optimizer tags, init
# ---------------------------------------------------------------------------------------------
def test_param_layout_and_tags():
    m = LoryMLP(_cfg())
    names = {n: tuple(p.shape) for n, p in m.named_parameters()}
    assert names == {
        "router.weight": (E, H),
        "experts.linear_fc1.weight": (E * 2 * FFN, H),
        "experts.linear_fc2.weight": (E * H, FFN),
    }
    assert m.experts.linear_fc1.weight.hyperball_head_split == (0, 2 * FFN)
    assert m.experts.linear_fc2.weight.hyperball_head_split == (0, H)
    assert not hasattr(m.router.weight, "hyperball_head_split")
    assert getattr(m.router.weight, "use_muon", True) is True
    m2 = LoryMLP(_cfg(moe_router_skip_muon=True))
    assert m2.router.weight.use_muon is False


def test_fan_in_init_per_expert_matrix():
    """--init-method-fan-in: every expert matrix is N(0, 1/fan_in) of ITS OWN fan-in (fc1: H,
    fc2: F), like the dense / grouped MLP matrices."""
    from megatron.core.utils import fan_in_init_method

    h, f, e = 64, 256, 4
    cfg = _cfg(
        hidden_size=h,
        moe_ffn_hidden_size=f,
        num_moe_experts=e,
        init_method=fan_in_init_method(),
        output_layer_init_method=fan_in_init_method(),
    )
    torch.manual_seed(0)
    m = LoryMLP(cfg)
    w1 = m.experts.linear_fc1.weight.detach().view(e, 2 * f, h)
    w2 = m.experts.linear_fc2.weight.detach().view(e, h, f)
    for i in range(e):
        assert w1[i].std().item() == pytest.approx(1 / math.sqrt(h), rel=0.05)
        assert w2[i].std().item() == pytest.approx(1 / math.sqrt(f), rel=0.05)
    assert not torch.equal(w1[0], w1[1])  # experts are initialized independently
    assert m.router.weight.std().item() == pytest.approx(1 / math.sqrt(h), rel=0.15)


def test_dense_ffn_copy_layout():
    """E2 (warmup -> Lory): one dense SwiGLU [2F, H] / [H, F] copied into every expert gives the
    dense FFN back for any routing weights (merge of identical experts)."""
    m = _lory()
    torch.manual_seed(5)
    d1 = torch.randn(2 * FFN, H, dtype=torch.float64)
    d2 = torch.randn(H, FFN, dtype=torch.float64)
    with torch.no_grad():
        m.experts.linear_fc1.weight.view(E, 2 * FFN, H).copy_(d1[None])
        m.experts.linear_fc2.weight.view(E, H, FFN).copy_(d2[None])
    x = torch.randn(2 * T, 2, H, dtype=torch.float64)
    g, u = (x @ d1.t()).chunk(2, -1)  # dense MLP GLU order: [gate; linear]
    torch.testing.assert_close(m.routed(x), (F.silu(g) * u) @ d2.t())


def test_muonh_per_expert_matrix():
    """MuonH on the stacked, tagged weights == MuonH on E separate expert matrices (the token
    preset's grouped experts: one TE ``weight{i}`` per expert): per-expert Newton-Schulz, update
    norm and hyperball radius."""
    from megatron.core.optimizer import emerging_optimizers as eo
    from megatron.core.optimizer.optimizer_config import OptimizerConfig

    if not eo.HAVE_EMERGING_OPTIMIZERS:
        pytest.skip("emerging_optimizers not installed")
    cfg = OptimizerConfig(
        optimizer="muonh",
        lr=5e-3,
        weight_decay=0.1,
        muon_coefficient_type="simple",
        muon_num_ns_steps=8,
        muon_fp32_matmul_prec="highest",
    )
    model_cfg = SimpleNamespace(
        num_attention_heads=2, num_query_groups=2, kv_channels=4, attention_output_gate=False
    )
    kwargs = eo._muonh_config_to_kwargs(cfg, [SimpleNamespace(config=model_cfg)], None)
    cls = eo._muonh_config_to_cls(cfg)

    m = LoryMLP(_cfg())
    stacked = [m.experts.linear_fc1.weight, m.experts.linear_fc2.weight]
    blocks = [(E, 2 * FFN, H), (E, H, FFN)]
    singles = [
        torch.nn.Parameter(w.detach().view(b)[i].clone()) for w, b in zip(stacked, blocks)
        for i in range(E)
    ]
    norms0 = [w.detach().view(b).norm(dim=(1, 2)) for w, b in zip(stacked, blocks)]
    opt_s = cls([{"params": stacked, "lr": 5e-3, "weight_decay": 0.1}], **kwargs)
    opt_1 = cls([{"params": singles, "lr": 5e-3, "weight_decay": 0.1}], **kwargs)
    torch.manual_seed(6)
    for _ in range(3):
        for w, b in zip(stacked, blocks):
            w.grad = torch.randn_like(w)
        for j, (w, b) in enumerate(zip(stacked, blocks)):
            for i in range(E):
                singles[j * E + i].grad = w.grad.view(b)[i].clone()
        opt_s.step()
        opt_1.step()
    for j, (w, b) in enumerate(zip(stacked, blocks)):
        for i in range(E):
            torch.testing.assert_close(w.detach().view(b)[i], singles[j * E + i].detach())
        torch.testing.assert_close(w.detach().view(b).norm(dim=(1, 2)), norms0[j])


# ---------------------------------------------------------------------------------------------
# Config and spec wiring
# ---------------------------------------------------------------------------------------------
def test_config_validation():
    cfg = _cfg()
    assert cfg.moe_lory and cfg.moe_lory_segment_size == T
    for bad, match in (
        (dict(moe_router_load_balancing_type="aux_loss"), "load-balancing"),
        (dict(moe_aux_loss_coeff=1e-2), "load-balancing"),
        (dict(moe_z_loss_coeff=1e-3), "z-loss"),
        (dict(gated_linear_unit=False), "SwiGLU"),
        (dict(moe_lory_segment_size=0), "segment_size"),
        (dict(mlp_chunks_for_training=2), "mlp_chunks"),
    ):
        with pytest.raises(ValueError, match=match):
            _cfg(**bad)
    # --moe-log-expert-load (launch.sh adds it to every MoE preset) is accepted as a no-op.
    assert _cfg(moe_log_expert_load=True).moe_log_expert_load
    # Default 256 (paper).
    from megatron.core.transformer.transformer_config import TransformerConfig

    assert TransformerConfig.__dataclass_fields__["moe_lory_segment_size"].default == 256


def test_decoder_spec_uses_lory_for_moe_layers():
    """moe_lory swaps only the MLP of the MoE layers of moe_layer_freq for LoryMLP (with the
    shared-expert builder); dense layers and the MoE layers' pre-MLP norm stay as they are."""
    from megatron.core.models.gpt.gpt_layer_specs import get_gpt_decoder_layer_specs
    from megatron.core.transformer.identity_op import IdentityOp

    cfg = _cfg(normalization="RMSNorm")
    specs = get_gpt_decoder_layer_specs(cfg, use_transformer_engine=False)
    assert len(specs) == 4
    mlps = [s.submodules.mlp for s in specs]
    assert getattr(mlps[0], "func", None) is not LoryMLP
    for mlp, s in zip(mlps[1:], specs[1:]):
        assert mlp.func is LoryMLP
        assert mlp.keywords["submodules"].shared_experts is not None
        assert s.submodules.pre_mlp_layernorm is not IdentityOp
    ref = get_gpt_decoder_layer_specs(_cfg(normalization="RMSNorm", moe_lory=False), False)
    assert ref[1].submodules.mlp.func is not LoryMLP  # the original spec was not mutated


@pytest.fixture
def gloo_mpu():
    """Single-process gloo world + Megatron model-parallel groups (TP = PP = 1), CPU only."""
    import os

    from megatron.core import parallel_state as ps

    if torch.cuda.is_available():
        pytest.skip("CPU-only gloo test (GPU runs cover this through test_lory_gpt_model_gpu)")
    if not torch.distributed.is_initialized():
        os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
        os.environ.setdefault("MASTER_PORT", "29531")
        torch.distributed.init_process_group("gloo", world_size=1, rank=0)
    if torch.distributed.get_world_size() != 1:
        pytest.skip("needs a single-process world")
    ps.initialize_model_parallel(1, 1)
    try:
        yield
    finally:
        ps.destroy_model_parallel()


def test_layer_with_shared_expert_cpu(gloo_mpu):
    """The spec-built LoryMLP (what a MoE layer of a moe_lory model gets) has the shared expert
    (SharedExpertMLP, width moe_shared_expert_intermediate_size); output = merged experts +
    shared expert, no bias; gradients reach every parameter."""
    from megatron.core.models.gpt.gpt_layer_specs import get_gpt_decoder_layer_specs
    from megatron.core.process_groups_config import ProcessGroupCollection
    from megatron.core.transformer.moe.shared_experts import SharedExpertMLP

    cfg = _cfg(normalization="RMSNorm")
    spec = get_gpt_decoder_layer_specs(cfg, use_transformer_engine=False)[1]
    pg = ProcessGroupCollection.use_mpu_process_groups()
    torch.manual_seed(0)
    m = spec.submodules.mlp(
        config=cfg, pg_collection=pg, is_mtp_layer=False, name="decoder.layers.1.mlp"
    )
    assert isinstance(m, LoryMLP) and isinstance(m.shared_experts, SharedExpertMLP)
    assert sorted(n for n, _ in m.named_parameters()) == [
        "experts.linear_fc1.weight",
        "experts.linear_fc2.weight",
        "router.weight",
        "shared_experts.linear_fc1.weight",
        "shared_experts.linear_fc2.weight",
    ]
    assert m.shared_experts.linear_fc1.weight.shape == (2 * 8, H)
    x = torch.randn(3 * T, 2, H, requires_grad=True)
    y, bias = m(x)
    assert bias is None
    sh = m.shared_experts(x)  # SharedExpertMLP returns the output tensor (no bias)
    torch.testing.assert_close(y, m.routed(x) + sh)
    y.pow(2).mean().backward()
    for n, p in m.named_parameters():
        assert p.grad is not None and p.grad.abs().sum() > 0, n


def test_sharded_state_dict_keys_cpu(gloo_mpu):
    """torch_dist checkpoint keys/shapes of a Lory layer (what E2's upcycle tool writes): full,
    replicated tensors (no TP/EP sharding)."""
    from megatron.core.models.gpt.gpt_layer_specs import get_gpt_decoder_layer_specs
    from megatron.core.process_groups_config import ProcessGroupCollection

    cfg = _cfg(normalization="RMSNorm")
    spec = get_gpt_decoder_layer_specs(cfg, use_transformer_engine=False)[1]
    m = spec.submodules.mlp(
        config=cfg,
        pg_collection=ProcessGroupCollection.use_mpu_process_groups(),
        is_mtp_layer=False,
        name="decoder.layers.1.mlp",
    )
    prefix = "decoder.layers.1.mlp."
    sd = m.sharded_state_dict(prefix=prefix)
    assert sorted(k for k in sd if not k.endswith("_extra_state")) == sorted(
        prefix + k
        for k in (
            "router.weight",
            "experts.linear_fc1.weight",
            "experts.linear_fc2.weight",
            "shared_experts.linear_fc1.weight",  # (a SwiGLU factory, as in any MLP)
            "shared_experts.linear_fc2.weight",
        )
    )
    shapes = {"router.weight": (E, H), "experts.linear_fc1.weight": (E * 2 * FFN, H),
              "experts.linear_fc2.weight": (E * H, FFN)}
    for k, shape in shapes.items():
        assert tuple(sd[prefix + k].global_shape) == shape, k
    for k in ("router.weight", "experts.linear_fc1.weight", "experts.linear_fc2.weight"):
        v = sd[prefix + k]
        assert tuple(v.local_shape) == tuple(v.global_shape)  # not sharded


# ---------------------------------------------------------------------------------------------
# GPU
# ---------------------------------------------------------------------------------------------
@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA (gtest.sh)")
def test_memory():
    """Run-4 shape (H 1280, 16 x SwiGLU 3072, T 256), micro-batch 1, sequence 8192, bf16: the
    merged branch keeps < 2 GB extra per layer, both retained for backward after forward and as
    the forward+backward peak over the parameters and their gradients."""
    from megatron.core.transformer.moe.lory import LoryExperts

    h, f, e, seg, S = 1280, 3072, 16, 256, 8192
    cfg = _cfg(
        hidden_size=h, moe_ffn_hidden_size=f, num_moe_experts=e, moe_lory_segment_size=seg,
        moe_shared_expert_intermediate_size=1024, num_attention_heads=16,
        params_dtype=torch.bfloat16, bf16=True, use_cpu_initialization=False,
    )
    dev = torch.device("cuda")
    m = LoryMLP(cfg).to(dev)  # merged branch only (no shared expert: that is a plain MLP)
    for p in m.parameters():  # gradients exist already (as Megatron's main_grad buffers do)
        p.grad = torch.zeros_like(p)
    x = torch.randn(S, 1, h, device=dev, dtype=torch.bfloat16, requires_grad=True)
    gy = torch.randn(S, 1, h, device=dev, dtype=torch.bfloat16)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    base = torch.cuda.memory_allocated()
    y = m.routed(x)
    torch.cuda.synchronize()
    retained = torch.cuda.memory_allocated() - base
    y.backward(gy)
    torch.cuda.synchronize()
    peak = torch.cuda.max_memory_allocated() - base
    gib = 1024**3
    print(f"lory layer: retained after fwd {retained / gib:.3f} GiB, fwd+bwd peak {peak / gib:.3f} GiB")
    assert retained < 2 * gib
    assert peak < 2 * gib
    assert isinstance(m.experts, LoryExperts)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA (gtest.sh)")
def test_lory_gpt_model_gpu():
    """A small GPTModel with the TE spec and moe_lory: MoE layers are LoryMLP with a shared expert,
    forward/backward run, every parameter gets a gradient, and the first segment is the only
    place where a later token changes an earlier logit."""
    from megatron.core.models.gpt import GPTModel
    from megatron.core.models.gpt.gpt_layer_specs import get_gpt_decoder_block_spec
    from megatron.core.tensor_parallel.random import model_parallel_cuda_manual_seed
    from tests.unit_tests.test_utilities import Utils

    Utils.initialize_model_parallel(1, 1)
    try:
        model_parallel_cuda_manual_seed(123)
        cfg = _cfg(
            hidden_size=64, num_attention_heads=4, moe_ffn_hidden_size=48,
            moe_shared_expert_intermediate_size=32, num_moe_experts=4, moe_lory_segment_size=8,
            use_cpu_initialization=False, normalization="RMSNorm",
            hidden_dropout=0.0, attention_dropout=0.0,  # deterministic for the causality check
        )
        spec = get_gpt_decoder_block_spec(cfg, use_transformer_engine=True)
        model = GPTModel(
            config=cfg, transformer_layer_spec=spec, vocab_size=128, max_sequence_length=32
        ).cuda()
        layers = model.decoder.layers
        assert not isinstance(layers[0].mlp, LoryMLP)
        assert all(isinstance(l.mlp, LoryMLP) for l in layers[1:])
        assert all(l.mlp.shared_experts is not None for l in layers[1:])
        tokens = torch.randint(0, 128, (2, 32), device="cuda")
        pos = torch.arange(32, device="cuda").unsqueeze(0).expand(2, -1)
        logits = model(tokens, pos, None)
        logits.float().pow(2).mean().backward()
        for n, p in model.named_parameters():
            assert p.grad is not None, n
        with torch.no_grad():
            t2 = tokens.clone()
            t2[:, 20:] = (t2[:, 20:] + 1) % 128
            l2 = model(t2, pos, None)
            base = model(tokens, pos, None)
        torch.testing.assert_close(l2[:, :20], base[:, :20])
    finally:
        Utils.destroy_model_parallel()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA (gtest.sh)")
def test_muonh_factory_per_expert_gpu():
    """Run path (bf16, --use-distributed-optimizer -> layer-wise MuonH): through the real optimizer
    factory, the Lory expert weights and the router land in MuonH, the tensors MuonH steps for the
    experts carry the per-expert split tag, and after steps every expert matrix keeps its norm."""
    from megatron.core.distributed import DistributedDataParallelConfig
    from megatron.core.models.gpt import GPTModel
    from megatron.core.models.gpt.gpt_layer_specs import get_gpt_decoder_block_spec
    from megatron.core.optimizer import get_megatron_optimizer
    from megatron.core.optimizer.muonh import TensorParallelMuonH
    from megatron.core.tensor_parallel.random import model_parallel_cuda_manual_seed
    from megatron.training.training import wrap_model_chunks_with_ddp
    from tests.unit_tests.optimizer.test_muonh import _recipe_config
    from tests.unit_tests.test_utilities import Utils

    h, f, e, seg = 64, 48, 4, 8
    Utils.initialize_model_parallel(1, 1)
    try:
        model_parallel_cuda_manual_seed(123)
        cfg = _cfg(
            hidden_size=h, num_attention_heads=4, moe_ffn_hidden_size=f, num_moe_experts=e,
            moe_shared_expert_intermediate_size=32, moe_lory_segment_size=seg,
            use_cpu_initialization=False, normalization="RMSNorm", bf16=True,
            params_dtype=torch.bfloat16,
        )
        spec = get_gpt_decoder_block_spec(cfg, use_transformer_engine=True)
        model = GPTModel(
            config=cfg, transformer_layer_spec=spec, vocab_size=128, max_sequence_length=32
        ).cuda()
        (ddp_model,) = wrap_model_chunks_with_ddp(
            [model], cfg, DistributedDataParallelConfig(use_distributed_optimizer=True),
            use_layer_wise_distributed_optimizer=True,
        )
        opt = get_megatron_optimizer(
            config=_recipe_config(bf16=True, use_distributed_optimizer=True),
            model_chunks=[ddp_model], use_gloo_process_groups=True,
        )

        def walk(o):
            for sub in getattr(o, "chained_optimizers", None) or [o]:
                inner = getattr(sub, "optimizer", sub)
                if inner is sub:
                    yield inner
                else:
                    yield from walk(inner)

        muonh = [t for o in walk(opt) if isinstance(o, TensorParallelMuonH)
                 for g in o.param_groups for t in g["params"]]
        fc1 = [t for t in muonh if tuple(t.shape) == (e * 2 * f, h)]
        fc2 = [t for t in muonh if tuple(t.shape) == (e * h, f)]
        router = [t for t in muonh if tuple(t.shape) == (e, h)]
        n_moe = cfg.num_layers - 1
        assert len(fc1) == len(fc2) == len(router) == n_moe
        assert all(t.hyperball_head_split == (0, 2 * f) for t in fc1)
        assert all(t.hyperball_head_split == (0, h) for t in fc2)
        assert all(getattr(t, "hyperball_head_split", None) is None for t in router)
        before = [t.detach().float().view(e, -1).norm(dim=1).clone() for t in fc1 + fc2]
        for _ in range(3):
            tokens = torch.randint(0, 128, (2, 32), device="cuda")
            pos = torch.arange(32, device="cuda").unsqueeze(0).expand(2, -1)
            ddp_model.zero_grad_buffer()
            opt.zero_grad()
            out = ddp_model(tokens, pos, None, labels=tokens)
            out.float().mean().backward()
            ddp_model.finish_grad_sync()
            ok, _, _ = opt.step()
            assert ok
        after = [t.detach().float().view(e, -1).norm(dim=1) for t in fc1 + fc2]
        for b, a in zip(before, after):
            torch.testing.assert_close(a, b, rtol=1e-3, atol=0)
    finally:
        Utils.destroy_model_parallel()


def test_lory_flops():
    """E2 (E1 review Minor 3): the FLOPs/MFU estimate counts the merged FFN once per token (any
    --moe-router-topk), the shared expert, and the merge (sum_e p_e W_e, 2*E*3*H*F per segment).
    Backward = 2x forward (the merge recompute is not model FLOPs, like activation recompute)."""
    from megatron.core.transformer.moe.lory import LoryMLP
    from megatron.core.transformer.moe.moe_layer import moe_flops

    tokens = 4 * 64
    for topk in (1, 4):
        cfg = _cfg(moe_router_topk=topk, moe_router_pre_softmax=topk == 1)
        per_ffn = 2 * 3 * tokens * H  # SwiGLU: 3 matmuls of 2*H*width FLOPs per token
        expected = per_ffn * FFN + per_ffn * 8 + 2 * E * 3 * H * FFN * (tokens // T)
        assert moe_flops(cfg, tokens) == pytest.approx(expected, rel=1e-12)
        m = LoryMLP(cfg)
        kw = dict(total_real_tokens_in_batch=tokens, seqlen_squared_sum_in_batch=0)
        assert m.estimate_flops(**kw) == pytest.approx(expected, rel=1e-12)
        assert m.estimate_flops(include_backward=True, **kw) == pytest.approx(3 * expected, rel=1e-12)
    # Non-Lory MoE unchanged: topk x routed + shared.
    plain = _cfg(moe_lory=False, moe_router_topk=2, moe_router_load_balancing_type="aux_loss")
    assert moe_flops(plain, tokens) == 2 * 3 * tokens * H * (2 * FFN + 8)
