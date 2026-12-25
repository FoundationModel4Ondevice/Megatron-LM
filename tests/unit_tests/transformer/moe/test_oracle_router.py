# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
"""Oracle-MoE (simplified) routers, a_t hand-off and collector — CPU tests.

    PYTHONPATH=<repo> python -m pytest tests/unit_tests/transformer/moe/test_oracle_router.py -q

Pure functions, config validation, both routers on a 1-rank gloo group with CPU buffers
(unfused routing paths), and a real TransformerLayer (local spec, CPU) to check the attention ->
router wiring and that no gradient reaches attention through the routing path.
"""
import os
import tempfile

import pytest
import torch
import torch.distributed as dist

from megatron.core.transformer.moe import oracle_router as orc
from megatron.core.transformer.moe.moe_utils import MoEAuxLossAutoScaler

E, K = 8, 4
H, HEADS, KV = 16, 4, 8  # a_t width D = 32 (!= H, so a shape mix-up cannot pass)
D = HEADS * KV
R = 6


def _cfg(**kw):
    from megatron.core.transformer.transformer_config import TransformerConfig

    base = dict(
        num_layers=3, hidden_size=H, num_attention_heads=HEADS, kv_channels=KV, num_moe_experts=E,
        moe_ffn_hidden_size=16, use_cpu_initialization=True, moe_router_topk=K,
        moe_router_dtype="fp32", add_bias_linear=False, moe_layer_freq=[0, 1, 1],
        moe_router_load_balancing_type="none", moe_aux_loss_coeff=0.0,
        moe_router_score_function="sigmoid",
    )
    base.update(kw)
    return TransformerConfig(**base)


def _qb(**kw):
    return dict(
        moe_router_load_balancing_type="quantile_balancing",
        moe_router_quantile_balancing_estimation_scope="global_batch",
        moe_router_qb_num_bins=100, **kw,
    )


# ---------------------------------------------------------------------------------------------
# Pure functions
# ---------------------------------------------------------------------------------------------
def test_oracle_logits_topk_is_euclidean_nearest_centres():
    """On unit vectors argmax cos = argmin Euclidean distance (Eq. 1 generalised to top-k)."""
    g = torch.Generator().manual_seed(0)
    for _ in range(1000 // 50):
        mean = torch.randn(D, generator=g)
        proj = torch.randn(D, R, generator=g)
        cent = torch.nn.functional.normalize(torch.randn(E, R, generator=g), dim=-1)
        a = torch.randn(50, D, generator=g) * 3
        logits = orc.oracle_logits(a, mean, proj, cent, 4.0)
        z = torch.nn.functional.normalize((a - mean) @ proj, dim=-1)
        dist_ = torch.cdist(z, cent)
        top_cos = logits.topk(K, dim=-1).indices.sort(-1).values
        top_euc = (-dist_).topk(K, dim=-1).indices.sort(-1).values
        assert torch.equal(top_cos, top_euc)
        # sigmoid is monotone: the top-k of sigmoid(logits) (bias 0) is the same set
        assert torch.equal(torch.sigmoid(logits).topk(K, -1).indices.sort(-1).values, top_euc)
        assert logits.abs().max() <= 4.0 + 1e-5


def test_oracle_logits_zero_projection_is_finite():
    mean = torch.ones(D)
    a = torch.ones(3, D)  # a - mean = 0 (the XSA first position is a_0 = 0; mean-equal rows too)
    out = orc.oracle_logits(a, mean, torch.randn(D, R), torch.nn.functional.normalize(torch.randn(E, R), dim=-1), 4.0)
    assert torch.isfinite(out).all() and torch.equal(out, torch.zeros_like(out))


def test_topk_switch_counts_brute_force():
    g = torch.Generator().manual_seed(1)
    S, B = 9, 3
    idx = torch.stack([torch.randperm(E, generator=g)[:K] for _ in range(S * B)]).view(S, B, K)
    rmap = torch.zeros(S, B, E, dtype=torch.bool).scatter_(-1, idx, True)
    top1 = idx[..., 0]
    new, sw1 = orc.topk_switch_counts(rmap, top1)
    ref_new, ref_sw = [], []
    for b in range(B):
        for s in range(1, S):
            ref_new.append(len(set(idx[s, b].tolist()) - set(idx[s - 1, b].tolist())))
            ref_sw.append(float(top1[s, b] != top1[s - 1, b]))
    assert new.item() == pytest.approx(sum(ref_new) / len(ref_new))
    assert sw1.item() == pytest.approx(sum(ref_sw) / len(ref_sw))
    # identical rows over time -> 0 (sequence axis, not batch rows)
    const = rmap[:1].expand(S, B, E)
    assert orc.topk_switch_counts(const, top1[:1].expand(S, B))[0].item() == 0


# ---------------------------------------------------------------------------------------------
# Config validation
# ---------------------------------------------------------------------------------------------
def test_config_accepts_presets():
    assert _cfg(moe_oracle_routing="centroid").moe_oracle_rank == 64
    assert _cfg(moe_oracle_routing="learned", **_qb()).moe_oracle_routing == "learned"
    assert _cfg(moe_oracle_routing="centroid", **_qb()).moe_oracle_routing == "centroid"
    assert _cfg(moe_oracle_collect="/x/y", **_qb()).moe_oracle_collect == "/x/y"
    # the a2a_nocg speed mode (router fusion + EP overlap, no CUDA graph) is accepted
    _cfg(moe_oracle_routing="centroid", moe_router_fusion=True)


@pytest.mark.parametrize(
    "kw,match",
    [
        (dict(cuda_graph_impl="transformer_engine"), "CUDA graphs"),
        (dict(moe_chunk_size=4), "(?i)chunk routing"),
        (dict(moe_stepped=True), "Stepped"),
        (dict(moe_z_loss_coeff=1e-3), "z-loss"),
        (dict(moe_router_load_balancing_type="aux_loss", moe_aux_loss_coeff=1e-2), "no gradient path"),
        (dict(recompute_granularity="full", recompute_method="uniform", recompute_num_layers=1), "recompute"),
        (dict(moe_oracle_collect="/x"), "plain token model"),
        (dict(moe_oracle_rank=0), "moe_oracle_rank"),
    ],
)
def test_config_rejects(kw, match):
    with pytest.raises(ValueError, match=match):
        _cfg(moe_oracle_routing="centroid", **kw)


def test_config_rejects_tp():
    with pytest.raises(ValueError, match="tensor parallelism"):
        _cfg(moe_oracle_routing="learned", tensor_model_parallel_size=2, sequence_parallel=False)


def test_metric_names():
    from megatron.training.training import _moe_loss_metric_names

    assert "oracle_switch_top4" not in _moe_loss_metric_names(_cfg())
    names_a = _moe_loss_metric_names(_cfg(moe_oracle_routing="learned", **_qb()))
    assert "oracle_switch_top4" in names_a and "oracle_assign_cos" not in names_a
    names_b = _moe_loss_metric_names(_cfg(moe_oracle_routing="centroid"))
    assert {"oracle_switch_top1", "oracle_switch_top4", "oracle_assign_cos", "oracle_margin"} <= set(names_b)


# ---------------------------------------------------------------------------------------------
# Routers on a 1-rank gloo group (CPU buffers)
# ---------------------------------------------------------------------------------------------
@pytest.fixture
def cpu_model_parallel(monkeypatch):
    from megatron.core import parallel_state as ps
    from megatron.core.transformer.moe.moe_logging import destroy_moe_metrics_tracker

    monkeypatch.setattr(torch.cuda, "current_device", lambda: torch.device("cpu"))
    # CPU torch has no CUDA RNG: the layer test's dropout forks become no-ops (dropout is 0).
    import contextlib

    from megatron.core.tensor_parallel import random as tp_random

    monkeypatch.setattr(tp_random.CudaRNGStatesTracker, "fork",
                        lambda self, name=None: contextlib.nullcontext())
    path = tempfile.mktemp()
    dist.init_process_group("gloo", init_method=f"file://{path}", rank=0, world_size=1)
    ps.initialize_model_parallel(1, 1)
    destroy_moe_metrics_tracker()
    MoEAuxLossAutoScaler.set_loss_scale(torch.tensor(1.0))
    orc.reset_oracle_collector()
    yield
    orc.reset_oracle_collector()
    destroy_moe_metrics_tracker()
    MoEAuxLossAutoScaler.main_loss_backward_scale = None
    ps.destroy_model_parallel()
    dist.destroy_process_group()


def _pgs():
    from megatron.core.process_groups_config import ProcessGroupCollection

    return ProcessGroupCollection.use_mpu_process_groups()


def _space(seed=0):
    g = torch.Generator().manual_seed(seed)
    return (
        torch.randn(D, generator=g),
        torch.linalg.qr(torch.randn(D, R, generator=g))[0],
        torch.nn.functional.normalize(torch.randn(E, R, generator=g), dim=-1),
    )


def _centroid_router(scale=4.0, **kw):
    r = orc.OracleCentroidRouter(_cfg(moe_oracle_routing="centroid", moe_oracle_rank=R,
                                      moe_oracle_scale=scale, **kw), pg_collection=_pgs())
    r.set_layer_number(2)
    m, p, c = _space()
    with torch.no_grad():
        r.oracle_mean.copy_(m)
        r.oracle_proj.copy_(p)
        r.oracle_centroids.copy_(c)
    return r.train()


S_, B_ = 7, 3


def test_centroid_router_routes_on_nearest_centres(cpu_model_parallel):
    r = _centroid_router()
    assert r.weight is None and not list(r.parameters())
    g = torch.Generator().manual_seed(3)
    a = torch.randn(S_, B_, D, generator=g)
    hidden = torch.randn(S_, B_, H, generator=g, requires_grad=True)
    r.set_oracle_input(a)
    probs, rmap = r(hidden)
    m, p, c = _space()
    logits = orc.oracle_logits(a, m, p, c, 4.0).view(-1, E)
    ref_idx = logits.topk(K, -1).indices
    ref_map = torch.zeros(S_ * B_, E, dtype=torch.bool).scatter_(-1, ref_idx, True)
    assert torch.equal(rmap, ref_map)
    s = torch.sigmoid(logits).gather(-1, ref_idx)
    ref_probs = torch.zeros(S_ * B_, E).scatter_(-1, ref_idx, s / s.sum(-1, keepdim=True))
    torch.testing.assert_close(probs, ref_probs)
    # no gradient anywhere on the routing path
    assert not probs.requires_grad
    # nearer centre -> larger weight
    top = probs.gather(-1, ref_idx)
    assert torch.all(top[:, :-1] >= top[:, 1:] - 1e-7)


def test_centroid_router_ignores_moe_input(cpu_model_parallel):
    r = _centroid_router()
    a = torch.randn(S_, B_, D)
    r.set_oracle_input(a)
    p1, m1 = r(torch.randn(S_, B_, H))
    r.set_oracle_input(a)
    p2, m2 = r(torch.randn(S_, B_, H) * 100)
    assert torch.equal(p1, p2) and torch.equal(m1, m2)


def test_slot_errors_and_consumption(cpu_model_parallel):
    r = _centroid_router()
    with pytest.raises(RuntimeError, match="no attention output"):
        r(torch.randn(S_, B_, H))
    with pytest.raises(RuntimeError, match="expected"):
        r.set_oracle_input(torch.randn(S_, B_, H))  # wrong width
    r.set_oracle_input(torch.randn(S_, B_, D))
    with pytest.raises(RuntimeError, match="before the previous one was routed"):
        r.set_oracle_input(torch.randn(S_, B_, D))
    r(torch.randn(S_, B_, H))
    assert r._oracle_input is None  # consumed
    with pytest.raises(RuntimeError, match="no attention output"):
        r(torch.randn(S_, B_, H))
    r.set_oracle_input(torch.randn(S_ + 1, B_, D))
    with pytest.raises(RuntimeError, match="does not match"):
        r(torch.randn(S_, B_, H))


def test_uninitialized_space_refused(cpu_model_parallel):
    r = orc.OracleCentroidRouter(_cfg(moe_oracle_routing="centroid", moe_oracle_rank=R),
                                 pg_collection=_pgs())
    r.set_layer_number(2)
    r.set_oracle_input(torch.randn(S_, B_, D))
    with pytest.raises(RuntimeError, match="not initialized"):
        r(torch.randn(S_, B_, H))


def test_centroid_state_dict_and_fp32(cpu_model_parallel):
    r = _centroid_router()
    sd = r.state_dict()
    assert set(sd) == {"oracle_mean", "oracle_proj", "oracle_centroids"}
    assert sd["oracle_proj"].shape == (D, R) and sd["oracle_centroids"].shape == (E, R)
    r2 = orc.OracleCentroidRouter(_cfg(moe_oracle_routing="centroid", moe_oracle_rank=R),
                                  pg_collection=_pgs())
    r2.load_state_dict(sd)
    assert all(torch.equal(getattr(r2, k), v) for k, v in sd.items())
    # Float16Module casts buffers to bf16; routing restores fp32 first
    r.bfloat16()
    r.set_oracle_input(torch.randn(S_, B_, D, dtype=torch.bfloat16))
    r(torch.randn(S_, B_, H, dtype=torch.bfloat16))
    assert r.oracle_proj.dtype == torch.float32
    assert r.state_dict()["oracle_centroids"].dtype == torch.float32


def test_centroid_with_qb_bias_still_works(cpu_model_parallel):
    """Design-B-with-QB stays possible (moe_router_load_balancing_type=quantile_balancing)."""
    r = _centroid_router(**_qb())
    assert r.expert_bias is not None
    r.set_oracle_input(torch.randn(S_, B_, D))
    probs, rmap = r(torch.randn(S_, B_, H))
    assert rmap.sum(-1).eq(K).all()


def test_centroid_metrics_recorded(cpu_model_parallel):
    from megatron.core.transformer.moe.moe_logging import get_moe_metrics_tracker

    r = _centroid_router()
    r.set_oracle_input(torch.randn(S_, B_, D))
    r(torch.randn(S_, B_, H))
    names = set(get_moe_metrics_tracker().metrics)
    assert {"oracle_switch_top1", "oracle_switch_top4", "oracle_assign_cos", "oracle_margin"} <= names


def test_learned_router_equals_topk_router_on_a(cpu_model_parallel):
    """Variant A = the stock TopKRouter (QB global_batch, sigmoid, top-4) applied to a_t."""
    from megatron.core.transformer.moe.router import TopKRouter

    torch.manual_seed(0)
    r = orc.OracleLearnedRouter(_cfg(moe_oracle_routing="learned", **_qb()), pg_collection=_pgs())
    r.set_layer_number(2)
    assert r.weight.shape == (E, D)
    ref = TopKRouter(_cfg(hidden_size=D, num_attention_heads=HEADS, kv_channels=KV, **_qb()),
                     pg_collection=_pgs())
    ref.set_layer_number(2)
    with torch.no_grad():
        ref.weight.copy_(r.weight)
        bias = torch.randn(E) * 0.05
        r.expert_bias.copy_(bias)
        ref.expert_bias.copy_(bias)
    r.train(), ref.train()
    g = torch.Generator().manual_seed(5)
    a = torch.randn(S_, B_, D, generator=g)
    probe = torch.randn(S_ * B_, E, generator=g)
    a_src = a.clone().requires_grad_(True)
    r.set_oracle_input(a_src * 1.0)
    p1, m1 = r(torch.randn(S_, B_, H))
    (p1 * probe).sum().backward()
    a_ref = a.clone().requires_grad_(True)
    p2, m2 = ref(a_ref)
    (p2 * probe).sum().backward()
    assert torch.equal(m1, m2)
    torch.testing.assert_close(p1, p2)
    torch.testing.assert_close(r.weight.grad, ref.weight.grad)
    assert a_src.grad is None  # a_t is detached: no gradient into attention
    assert a_ref.grad is not None and a_ref.grad.abs().sum() > 0  # (the reference does flow)


def test_learned_router_init_is_fan_in(cpu_model_parallel):
    from megatron.core.utils import fan_in_init_method

    r = orc.OracleLearnedRouter(_cfg(moe_oracle_routing="learned", init_method=fan_in_init_method()),
                                pg_collection=_pgs())
    assert r.weight.std().item() == pytest.approx(1 / D ** 0.5, rel=0.15)


# ---------------------------------------------------------------------------------------------
# Collector
# ---------------------------------------------------------------------------------------------
def test_collector_quotas_rows_and_file(tmp_path):
    prefix = str(tmp_path / "col" / "a")
    c = orc.OracleCollector(prefix, rows=40, seqs=4, seed=7)
    for i in (1, 2):
        c.register(i)
    assert c.quotas() == (4, 10)
    g = torch.Generator().manual_seed(0)
    srcs = {1: [], 2: []}
    for _mb in range(3):  # micro-batches of 2 sequences; only the first 4 sequences are used
        for i in (1, 2):
            a = torch.randn(16, 2, D, generator=g)
            srcs[i].append(a)
            c.record(i, a)
    assert c.written == prefix + ".rank00000.pt"
    out = torch.load(c.written)
    for i in (1, 2):
        x, pos = out["layers"][i], out["positions"][i]
        assert x.shape == (40, D) and x.dtype == torch.bfloat16 and pos.shape == (4, 10)
        seqs = [srcs[i][0][:, 0], srcs[i][0][:, 1], srcs[i][1][:, 0], srcs[i][1][:, 1]]
        for j in range(4):
            assert len(set(pos[j].tolist())) == 10
            torch.testing.assert_close(x[10 * j : 10 * (j + 1)], seqs[j][pos[j]].bfloat16())
    assert not torch.equal(out["positions"][1], out["positions"][2])  # layers draw independently
    c.record(1, torch.randn(16, 2, D))  # after writing: no-op
    assert out["meta"]["seqs_per_rank"] == 4


# ---------------------------------------------------------------------------------------------
# Real TransformerLayer (local spec, CPU): attention -> router wiring, no gradient via routing
# ---------------------------------------------------------------------------------------------
def _layer(cfg, layer_number=2):
    from megatron.core.models.gpt.gpt_layer_specs import get_gpt_layer_local_spec
    from megatron.core.transformer.transformer_layer import TransformerLayer

    spec = get_gpt_layer_local_spec(num_experts=E, moe_grouped_gemm=False)
    return TransformerLayer(cfg, spec.submodules, layer_number=layer_number)


def _layer_cfg(**kw):
    return _cfg(moe_token_dispatcher_type="allgather", attention_backend="local", bf16=False,
                attention_dropout=0.0, hidden_dropout=0.0,
                params_dtype=torch.float32, **kw)


def test_layer_wiring_centroid(cpu_model_parallel):
    from megatron.core.transformer.moe.moe_layer import MoELayer

    torch.manual_seed(0)
    layer = _layer(_layer_cfg(moe_oracle_routing="centroid", moe_oracle_rank=R))
    assert isinstance(layer.mlp, MoELayer)
    router = layer.mlp.router
    assert isinstance(router, orc.OracleCentroidRouter)
    # the sink is a bound method, not a registered submodule: no duplicate state-dict keys
    assert layer.self_attention.oracle_sink == router.set_oracle_input
    keys = list(layer.state_dict())
    assert sum(k.endswith("oracle_mean") for k in keys) == 1
    assert not any(k.endswith("router.weight") for k in keys)
    m, p, c = _space()
    with torch.no_grad():
        router.oracle_mean.copy_(m), router.oracle_proj.copy_(p), router.oracle_centroids.copy_(c)
    seen = {}
    orig = router.set_oracle_input

    def spy(a):
        seen["a"] = a
        orig(a)

    layer.self_attention.oracle_sink = spy
    S, B = 6, 2
    x = torch.randn(S, B, H, requires_grad=True)
    mask = torch.triu(torch.ones(S, S, dtype=torch.bool), diagonal=1)[None, None]
    out, _ = layer(x, attention_mask=mask)
    assert seen["a"].shape == (S, B, D) and not seen["a"].requires_grad
    assert router._oracle_input is None  # consumed by the routing of this forward
    out.sum().backward()
    # attention still trains through the residual stream and the experts
    assert layer.self_attention.linear_qkv.weight.grad.abs().sum() > 0


def test_layer_wiring_learned_detached(cpu_model_parallel):
    """With a learned gate, the gate trains but the routing path adds no gradient to attention:
    attention grads are identical when the probs' gradient is cut (expert weights frozen probe)."""
    torch.manual_seed(0)
    cfg = _layer_cfg(moe_oracle_routing="learned")
    layer = _layer(cfg)
    assert isinstance(layer.mlp.router, orc.OracleLearnedRouter)
    S, B = 6, 2
    x = torch.randn(S, B, H)
    mask = torch.triu(torch.ones(S, S, dtype=torch.bool), diagonal=1)[None, None]
    out, _ = layer(x, attention_mask=mask)
    out.square().sum().backward()
    g_gate = layer.mlp.router.weight.grad.clone()
    g_qkv = layer.self_attention.linear_qkv.weight.grad.clone()
    assert g_gate.abs().sum() > 0
    # same forward, but the router's logits detached entirely (no gate gradient at all)
    layer.zero_grad(set_to_none=True)
    router = layer.mlp.router
    orig_gating = router.gating
    router.gating = lambda inp: orig_gating(inp).detach()
    out2, _ = layer(x, attention_mask=mask)
    out2.square().sum().backward()
    torch.testing.assert_close(out2, out)
    torch.testing.assert_close(layer.self_attention.linear_qkv.weight.grad, g_qkv)


def test_layer_collect_mode(cpu_model_parallel, tmp_path):
    prefix = str(tmp_path / "c")
    cfg = _layer_cfg(moe_oracle_collect=prefix, moe_oracle_collect_rows=8, moe_oracle_collect_seqs=2,
                     **_qb())
    layer = _layer(cfg, layer_number=3)
    assert type(layer.mlp.router).__name__ == "TopKRouter"
    S, B = 6, 2
    mask = torch.triu(torch.ones(S, S, dtype=torch.bool), diagonal=1)[None, None]
    layer(torch.randn(S, B, H), attention_mask=mask)
    path = prefix + ".rank00000.pt"
    assert os.path.exists(path)
    out = torch.load(path)
    assert list(out["layers"]) == [2]  # 0-based index of layer_number 3
    assert out["layers"][2].shape == (8, D)
