# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
"""Oracle-MoE routers on one GPU (TE paths the CPU test cannot reach):

    W=/groups/AI-LMM/users/taehwak.kwon/research/Megatron-LM-oracle
    (inside the training container, 1 GPU)  cd $W && PYTHONPATH=$W:<pylibs> python -m pytest \
        tests/unit_tests/transformer/moe/test_oracle_router_gpu.py -q
    (runs/tools/oracle_smoke.sbatch runs it first)

1. Router fusion (TE fused top-k / fused QB) on/off gives the same routing for both routers.
2. A TE MoE layer (alltoall, grouped GEMM, permute fusion, as the presets) trains with the centroid
   router: probs carry no gradient through the fused permute, experts / attention still get grads.
3. Causality: changing tokens after position t leaves the routing of positions <= t unchanged
   (a_t is a causal attention output), with TE attention + XSA as in the presets.
"""
import pytest
import torch

from megatron.core.process_groups_config import ProcessGroupCollection
from megatron.core.transformer.moe import oracle_router as orc
from megatron.core.transformer.moe.moe_logging import destroy_moe_metrics_tracker
from megatron.core.transformer.moe.moe_utils import MoEAuxLossAutoScaler
from megatron.core.transformer.transformer_config import TransformerConfig
from tests.unit_tests.test_utilities import Utils

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")

S, B, H, HEADS, KV, E, K, R = 64, 2, 64, 4, 32, 16, 4, 8
D = HEADS * KV


@pytest.fixture
def model_parallel():
    from megatron.training.initialize import _set_random_seed

    Utils.initialize_model_parallel(1, 1)
    _set_random_seed(seed_=123, data_parallel_random_init=False)
    MoEAuxLossAutoScaler.set_loss_scale(torch.tensor(1.0, device="cuda"))
    orc.reset_oracle_collector()
    yield
    destroy_moe_metrics_tracker()
    MoEAuxLossAutoScaler.main_loss_backward_scale = None
    Utils.destroy_model_parallel()


def _cfg(mode, fusion=False, qb=False, **kw):
    lb = dict(moe_router_load_balancing_type="none")
    if qb:
        lb = dict(moe_router_load_balancing_type="quantile_balancing",
                  moe_router_quantile_balancing_estimation_scope="global_batch",
                  moe_router_qb_num_bins=1000)
    base = dict(
        num_layers=3, hidden_size=H, num_attention_heads=HEADS, kv_channels=KV, num_moe_experts=E,
        moe_ffn_hidden_size=32, moe_router_topk=K, moe_router_dtype="fp32", add_bias_linear=False,
        moe_layer_freq=[0, 1, 1], moe_aux_loss_coeff=0.0, moe_router_score_function="sigmoid",
        moe_router_fusion=fusion, moe_oracle_routing=mode, moe_oracle_rank=R,
        moe_token_dispatcher_type="alltoall", **lb,
    )
    base.update(kw)
    return TransformerConfig(**base)


def _space(seed=0):
    g = torch.Generator().manual_seed(seed)
    return (torch.randn(D, generator=g), torch.linalg.qr(torch.randn(D, R, generator=g))[0],
            torch.nn.functional.normalize(torch.randn(E, R, generator=g), dim=-1))


def _set_space(router):
    m, p, c = _space()
    with torch.no_grad():
        router.oracle_mean.copy_(m), router.oracle_proj.copy_(p), router.oracle_centroids.copy_(c)


@pytest.mark.parametrize("mode,qb", [("centroid", False), ("centroid", True), ("learned", True)])
def test_router_fusion_same_routing(model_parallel, mode, qb):
    cls = orc.OracleCentroidRouter if mode == "centroid" else orc.OracleLearnedRouter
    g = torch.Generator(device="cuda").manual_seed(0)
    a = torch.randn(S, B, D, device="cuda", generator=g)
    outs = []
    for fusion in (False, True):
        torch.manual_seed(0)
        r = cls(_cfg(mode, fusion=fusion, qb=qb), pg_collection=ProcessGroupCollection.use_mpu_process_groups()).cuda()
        r.set_layer_number(2)
        if mode == "centroid":
            _set_space(r)
        else:
            with torch.no_grad():
                r.weight.copy_(torch.randn(E, D, generator=torch.Generator().manual_seed(1)).cuda() / D ** 0.5)
        r.train()
        r.set_oracle_input(a)
        probs, rmap = r(torch.randn(S, B, H, device="cuda"))
        outs.append((probs.detach().float(), rmap))
    assert torch.equal(outs[0][1], outs[1][1])
    torch.testing.assert_close(outs[0][0], outs[1][0], atol=1e-5, rtol=1e-4)


def _te_layer(cfg, layer_number=2):
    from megatron.core.models.gpt.gpt_layer_specs import get_gpt_layer_with_transformer_engine_spec
    from megatron.core.transformer.transformer_layer import TransformerLayer

    spec = get_gpt_layer_with_transformer_engine_spec(num_experts=E, moe_grouped_gemm=True)
    return TransformerLayer(cfg, spec.submodules, layer_number=layer_number).cuda()


def _layer_cfg(mode, **kw):
    return _cfg(mode, moe_grouped_gemm=True, moe_permute_fusion=True, bf16=True, params_dtype=torch.bfloat16,
                attention_dropout=0.0, hidden_dropout=0.0, exclusive_self_attention=True, **kw)


def test_te_layer_trains_with_centroid_router(model_parallel):
    layer = _te_layer(_layer_cfg("centroid"))
    _set_space(layer.mlp.router)
    layer.train()
    x = torch.randn(S, B, H, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    out, _ = layer(x, attention_mask=None)
    out.float().square().sum().backward()
    assert torch.isfinite(out.float()).all()
    assert layer.self_attention.linear_qkv.weight.grad.abs().sum() > 0
    grads = [p.grad for n, p in layer.mlp.experts.named_parameters() if p.grad is not None]
    assert grads and sum(g.float().abs().sum() for g in grads) > 0
    assert layer.mlp.router.weight is None


def test_causal_routing(model_parallel):
    """Routing of positions <= t depends only on tokens <= t (a_t is causal)."""
    for mode in ("centroid", "learned"):
        layer = _te_layer(_layer_cfg(mode, qb=(mode == "learned")))
        if mode == "centroid":
            _set_space(layer.mlp.router)
        layer.eval()  # no QB histogram update between the two forwards
        maps = []
        orig = layer.mlp.router.routing

        def spy(logits, *a, _o=orig, **k):
            p, m = _o(logits, *a, **k)
            maps.append(m.view(S, B, E).clone())
            return p, m

        layer.mlp.router.routing = spy
        x = torch.randn(S, B, H, device="cuda", dtype=torch.bfloat16)
        t = S // 2
        x2 = x.clone()
        x2[t + 1:] = torch.randn_like(x2[t + 1:])
        with torch.no_grad():
            layer(x, attention_mask=None)
            layer(x2, attention_mask=None)
        assert torch.equal(maps[0][: t + 1], maps[1][: t + 1]), mode
        assert not torch.equal(maps[0][t + 1:], maps[1][t + 1:]), mode  # the check discriminates
