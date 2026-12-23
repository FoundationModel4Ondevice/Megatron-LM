"""GPU test: RouteRecorder on real Megatron routers (MoELayer + TopKRouter with global-batch QB, fused and
unfused TE router, and ChunkTopKRouter), one GPU:

  GPUS=1 research/runs/tools/gtest.sh env PYTHONPATH=<this worktree>:<research/runs/pylibs> \
      python -m pytest <this worktree>/examples/moe_baselines/tests/test_route_trace_gpu.py -q

(gtest.sh defaults to research/Megatron-LM as working directory: run it from / pass this worktree.)
Checks: the recorded sets equal the router's own routing map; the selection recomputed from the router's
input/weight/bias agrees (self-check 1.0) on the fused TE path too; chunk-constancy holds and the
shared-only chunk records no expert; LES predictions are recorded for every MoE layer; the manual RMSNorm used
for the first MoE layer's LES prediction matches a real TE LayerNormLinear (its layernorm output and, through
route_trace.fused_norm_linear_check, its linear output), with and without zero-centered gamma.
"""
import os
import sys

import pytest
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', 'bench'))
sys.path.insert(0, HERE)

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason='needs CUDA (gtest.sh)')

S, H, E, K = 64, 16, 8, 2
QB = dict(moe_router_load_balancing_type='quantile_balancing',
          moe_router_quantile_balancing_estimation_scope='global_batch', moe_router_qb_num_bins=1000,
          moe_aux_loss_coeff=0.0, moe_router_score_function='sigmoid')


@pytest.fixture
def model_parallel():
    from megatron.core.transformer.moe.moe_logging import destroy_moe_metrics_tracker
    from megatron.training.initialize import _set_random_seed
    from tests.unit_tests.test_utilities import Utils

    Utils.initialize_model_parallel(1, 1)
    _set_random_seed(seed_=123, data_parallel_random_init=False)
    yield
    destroy_moe_metrics_tracker()
    Utils.destroy_model_parallel()


def _moe_layer(chunk=None, fusion=False):
    from megatron.core.models.gpt.gpt_layer_specs import get_gpt_layer_local_submodules
    from megatron.core.transformer.moe.moe_layer import MoELayer
    from megatron.core.transformer.spec_utils import get_submodules
    from megatron.core.transformer.transformer_config import TransformerConfig

    kw = dict(moe_chunk_size=chunk, moe_chunk_pooling='last') if chunk else {}
    cfg = TransformerConfig(num_layers=1, hidden_size=H, num_attention_heads=4, num_moe_experts=E,
                            moe_ffn_hidden_size=16, moe_shared_expert_intermediate_size=16,
                            use_cpu_initialization=True, moe_router_topk=K, moe_router_dtype='fp32',
                            moe_token_dispatcher_type='alltoall', add_bias_linear=False,
                            moe_router_fusion=fusion, **QB, **kw)
    layer = MoELayer(cfg, get_submodules(get_gpt_layer_local_submodules(num_experts=E).mlp), layer_number=1)
    layer = layer.cuda().eval()
    with torch.no_grad():
        layer.router.expert_bias.copy_(torch.randn(E, device='cuda') * 0.05)
    return layer


class _MoEMLP(torch.nn.Module):
    def __init__(self, layer):
        super().__init__()
        # registered first so named_modules() reports it as decoder.layers.<n>.mlp.router (as in the GPT model)
        self.router = layer.router
        self.layer = layer

    def forward(self, x):
        return self.layer(x)[0]


@pytest.mark.parametrize('fusion', [False, True])
def test_token_router(model_parallel, fusion):
    import route_trace as rt
    from megatron.core.transformer.moe.moe_utils import fused_topk_with_score_function_supports_qb
    from test_route_trace import DenseMLP, FakeRMSNorm, IdentityOp, Layer, Toy

    if fusion and not fused_topk_with_score_function_supports_qb:
        pytest.skip('TE fused QB router not available')
    moes = [_moe_layer(fusion=fusion) for _ in range(2)]
    model = Toy([Layer(DenseMLP(), IdentityOp())] + [Layer(_MoEMLP(m), FakeRMSNorm()) for m in moes]).cuda()
    seen = {}
    for i, m in enumerate(moes):
        m.router.register_forward_hook(lambda mod, a, out, i=i: seen.__setitem__(i, out))
    rec = rt.RouteRecorder(model, les_k=4).attach()
    rec.arm()
    with torch.no_grad():
        model(torch.randn(S, 1, H, device='cuda'))
    out = rec.finish(None)
    assert out['sel'].shape == (2, S, K) and out['pred'].shape == (2, S, 4)
    assert min(out['selfcheck']) == 1.0
    for i in range(2):
        probs, rmap = seen[i]
        if rmap.dtype != torch.bool:
            rmap = torch.zeros(S, E, dtype=torch.bool, device='cuda').scatter_(1, rmap.long(), True)
        got = torch.zeros(S, E, dtype=torch.bool)
        got.scatter_(1, torch.from_numpy(out['sel'][i]).long(), True)
        assert torch.equal(got, rmap.cpu())


def test_chunk_router(model_parallel):
    import route_trace as rt
    from test_route_trace import DenseMLP, FakeRMSNorm, IdentityOp, Layer, Toy

    moes = [_moe_layer(chunk=16) for _ in range(2)]
    assert type(moes[0].router).__name__ == 'ChunkTopKRouter'
    model = Toy([Layer(DenseMLP(), IdentityOp())] + [Layer(_MoEMLP(m), FakeRMSNorm()) for m in moes]).cuda()
    rec = rt.RouteRecorder(model, les_k=4).attach()
    assert rec.les_k == 0
    rec.arm()
    with torch.no_grad():
        model(torch.randn(S, 1, H, device='cuda'))
    out = rec.finish(None)
    assert out['layout_checked'] == 2
    assert (out['sel'][:, :16] == rt.NONE).all() and (out['sel'][:, 16:] != rt.NONE).all()


@pytest.mark.parametrize('zc', [False, True])
def test_manual_rmsnorm_vs_te_layernorm_linear(model_parallel, zc, capsys):
    """M1 review Important #1: the first MoE layer's LES predictor input is rt.rms_norm(h, fc1.layer_norm_weight,
    fc1.eps, fc1.zero_centered_gamma) on the dense layer's fused TE LayerNormLinear. Compare it with TE itself."""
    import transformer_engine.pytorch as te

    import route_trace as rt
    from megatron.core.extensions.transformer_engine import TELayerNormColumnParallelLinear
    from megatron.core.transformer.transformer_config import TransformerConfig

    Hh, F, N, Ee = 256, 512, 2048, 64
    g = torch.Generator(device='cuda').manual_seed(7)
    x = torch.randn(N, 1, Hh, device='cuda', generator=g).to(torch.bfloat16) * 3
    gain = (torch.rand(Hh, device='cuda', generator=g) * 0.4 + (0.0 if zc else 0.8)).to(torch.bfloat16)

    # (1) TE's own layernorm output
    ln = te.LayerNormLinear(Hh, F, normalization='RMSNorm', bias=False, eps=1e-5, params_dtype=torch.bfloat16,
                            return_layernorm_output=True, zero_centered_gamma=zc).cuda()
    with torch.no_grad():
        ln.layer_norm_weight.copy_(gain)
        y, ln_out = ln(x)
    w, eps, zc_read = rt._norm_params(ln, None, fused=True)
    assert zc_read == zc and eps == pytest.approx(1e-5)
    xm = rt.rms_norm(x, w, eps, zc_read)
    d = (xm.float() - ln_out.float()).abs()
    rel = float((xm.float() - ln_out.float()).norm() / ln_out.float().norm())
    router = torch.randn(Ee, Hh, device='cuda', generator=g)
    bias = torch.randn(Ee, device='cuda', generator=g) * 0.05
    t_m = rt.topk_select(xm.float().reshape(N, Hh) @ router.t(), 'sigmoid', bias, 8).sort(1).values
    t_te = rt.topk_select(ln_out.float().reshape(N, Hh) @ router.t(), 'sigmoid', bias, 8).sort(1).values
    agree = float((t_m == t_te).all(1).float().mean())
    chk_te = rt.fused_norm_linear_check(x, ln, (y, None), None)

    # (2) Megatron's wrapper (the module class of the dense layer's linear_fc1)
    cfg = TransformerConfig(num_layers=1, hidden_size=Hh, num_attention_heads=4, normalization='RMSNorm',
                            layernorm_zero_centered_gamma=zc, layernorm_epsilon=1e-5, add_bias_linear=False,
                            params_dtype=torch.bfloat16, bf16=True, use_cpu_initialization=False)
    fc1 = TELayerNormColumnParallelLinear(Hh, F, config=cfg, init_method=lambda t: torch.nn.init.normal_(t, std=0.02),
                                          gather_output=False, bias=False, skip_bias_add=False,
                                          is_expert=False).cuda()
    with torch.no_grad():
        fc1.layer_norm_weight.copy_(gain)
        out = fc1(x)
    chk_mc = rt.fused_norm_linear_check(x, fc1, out, cfg)
    with capsys.disabled():
        print(f'\n[les-norm zc={zc}] layernorm out: rel {rel:.3e} max|d| {float(d.max()):.3e}; top-8 agreement {agree:.5f}; '
              f'fc1 check TE {chk_te}; Megatron wrapper {chk_mc}')
    assert rel < 1e-2 and agree >= 0.99
    assert chk_te['rel_err'] < 0.02 and chk_mc['rel_err'] < 0.02
