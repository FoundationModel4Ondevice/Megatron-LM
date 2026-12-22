"""GPU test: RouteRecorder on real Megatron routers (MoELayer + TopKRouter with global-batch QB, fused and
unfused TE router, and ChunkTopKRouter), one GPU:

  GPUS=1 research/runs/tools/gtest.sh env PYTHONPATH=<this worktree>:<research/runs/pylibs> \
      python -m pytest <this worktree>/examples/moe_baselines/tests/test_route_trace_gpu.py -q

(gtest.sh defaults to research/Megatron-LM as working directory: run it from / pass this worktree.)
Checks: the recorded sets equal the router's own routing map; the selection recomputed from the router's
input/weight/bias agrees (self-check 1.0) on the fused TE path too; chunk-constancy holds and the
shared-only chunk records no expert; LES predictions are recorded for every MoE layer.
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
