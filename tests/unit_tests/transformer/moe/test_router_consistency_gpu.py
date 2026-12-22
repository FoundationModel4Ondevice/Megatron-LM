# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
"""StickyMoE consistency loss through TopKRouter on one GPU, incl. the TE fused QB router
(--moe-router-fusion, used by token_qb / sticky_qb PRESET_SPEED=full):

    B2=/groups/AI-LMM/users/taehwak.kwon/research/Megatron-LM-b2
    GPUS=1 research/runs/tools/gtest.sh env \
        PYTHONPATH=$B2:/groups/AI-LMM/users/taehwak.kwon/research/runs/pylibs \
        bash -c "cd $B2 && python -m pytest tests/unit_tests/transformer/moe/test_router_consistency_gpu.py -q"

(gtest.sh / ctest.sh default to research/Megatron-LM, which does not have this flag.)
With flex + fused routing the router returns compact [N, topk] probs; the probe follows probs.shape.

The pure functions and the unfused CPU router are tested in test_router_consistency.py.
"""
import pytest
import torch

from megatron.core.process_groups_config import ProcessGroupCollection
from megatron.core.transformer.moe.moe_logging import destroy_moe_metrics_tracker
from megatron.core.transformer.moe.moe_utils import (
    MoEAuxLossAutoScaler,
    fused_topk_with_score_function_supports_qb,
)
from megatron.core.transformer.moe.router import TopKRouter
from megatron.core.transformer.transformer_config import TransformerConfig
from tests.unit_tests.test_utilities import Utils

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA (gtest.sh)")

S, B, H, E, K, NUM_MOE = 64, 2, 32, 16, 4, 2


@pytest.fixture
def model_parallel():
    Utils.initialize_model_parallel(1, 1)
    MoEAuxLossAutoScaler.set_loss_scale(torch.tensor(1.0, device="cuda"))
    yield
    destroy_moe_metrics_tracker()
    MoEAuxLossAutoScaler.main_loss_backward_scale = None
    Utils.destroy_model_parallel()


def _router(coeff, fusion, w, b, dispatcher):
    cfg = TransformerConfig(
        num_layers=3, hidden_size=H, num_attention_heads=4, num_moe_experts=E,
        moe_ffn_hidden_size=16, use_cpu_initialization=True, moe_router_topk=K,
        moe_router_dtype="fp32", add_bias_linear=False, moe_layer_freq=[0, 1, 1],
        moe_router_load_balancing_type="quantile_balancing",
        moe_router_quantile_balancing_estimation_scope="global_batch",
        moe_router_qb_num_bins=1000, moe_aux_loss_coeff=0.0, moe_router_score_function="sigmoid",
        moe_router_fusion=fusion, moe_router_consistency_loss_coeff=coeff,
        moe_token_dispatcher_type=dispatcher,
    )
    r = TopKRouter(cfg, pg_collection=ProcessGroupCollection.use_mpu_process_groups()).cuda()
    r.set_layer_number(2)
    with torch.no_grad():
        r.weight.copy_(w)
        r.expert_bias.copy_(b)
    return r.train()


def _ref_loss(x, w):
    logits = torch.einsum("sbh,eh->bse", x.to(w.dtype), w)
    p = torch.sigmoid(logits)
    p = p / p.sum(-1, keepdim=True)
    return (p[:, 1:] - p[:, :-1]).pow(2).sum(-1).mean()


@pytest.mark.parametrize("dispatcher", ["alltoall", "flex"])
@pytest.mark.parametrize("fusion", [False, True], ids=["unfused", "router_fusion"])
def test_consistency_loss_fused_and_unfused(model_parallel, fusion, dispatcher):
    if fusion and not fused_topk_with_score_function_supports_qb:
        pytest.skip("TE without fused QB")
    lam = 0.3
    g = torch.Generator(device="cuda").manual_seed(0)
    w = torch.randn(E, H, device="cuda", generator=g) * 0.5
    b = torch.randn(E, device="cuda", generator=g) * 0.05
    x0 = torch.randn(S, B, H, device="cuda", generator=g)

    def run(coeff, probe_scale=1.0):
        r = _router(coeff, fusion, w, b, dispatcher)
        x = x0.clone().requires_grad_(True)
        probs, rmap = r(x)
        # [S*B, E], or compact [S*B, topk] for flex + fused dense routing; same probe both runs
        gp = torch.Generator(device="cuda").manual_seed(1)
        probe = torch.randn(probs.shape, device="cuda", generator=gp) * probe_scale
        (probs * probe).sum().backward()
        return probs.detach(), rmap, r.weight.grad.clone(), x.grad.clone(), r.qb_histogram.clone()

    p0, m0, _, _, h0 = run(0.0)
    p1, m1, _, _, h1 = run(lam)
    # forward, routing and the K3 histogram are untouched by the loss
    assert torch.equal(p0, p1) and torch.equal(m0, m1) and torch.equal(h0, h1)
    # fp64 reference of the extra gradient
    wr = w.double().requires_grad_(True)
    xr = x0.double().requires_grad_(True)
    (lam / NUM_MOE * _ref_loss(xr, wr)).backward()
    # On GPU the fp32 router GEMMs go through TE general_gemm (cuBLASLt TF32 compute, rel. error ~3e-4), so a
    # probe-path gradient of O(1) would swamp the O(1e-4) loss gradient in gw(λ) - gw(0). Check (a) the loss
    # gradient alone (probe 0) and (b) the combined backward with a small probe, both against the fp64 reference.
    _, _, gwl, gxl, _ = run(lam, 0.0)
    for got, ref in ((gwl, wr.grad), (gxl, xr.grad)):
        torch.testing.assert_close(got.double(), ref, rtol=5e-3, atol=5e-3 * ref.abs().max().item())
    eps = 1e-3
    _, _, gw0, gx0, _ = run(0.0, eps)
    _, _, gw1, gx1, _ = run(lam, eps)
    for got, ref, base in ((gw1 - gw0, wr.grad, gw0), (gx1 - gx0, xr.grad, gx0)):
        tol = 5e-3 * ref.abs().max().item() + 2e-3 * base.abs().max().item()
        torch.testing.assert_close(got.double(), ref, rtol=5e-3, atol=tol)
