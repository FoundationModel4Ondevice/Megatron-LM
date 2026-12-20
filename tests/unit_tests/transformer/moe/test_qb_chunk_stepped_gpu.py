# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
"""Global-batch QB (K3) through ChunkTopKRouter / SteppedRouter on one GPU (F6):

    GPUS=1 research/runs/tools/gtest.sh python -m pytest \
        tests/unit_tests/transformer/moe/test_qb_chunk_stepped_gpu.py -q

The pure functions and the config are tested on CPU in test_qb_chunk_stepped.py.
"""
from typing import cast

import pytest
import torch

from megatron.core.distributed.finalize_model_grads import (
    _update_router_expert_bias_with_quantile,
    reset_model_temporary_tensors,
)
from megatron.core.models.gpt.gpt_layer_specs import get_gpt_layer_local_submodules
from megatron.core.transformer.moe import chunk_router as cr
from megatron.core.transformer import marker_attention as ma
from megatron.core.transformer.moe import stepped as st
from megatron.core.transformer.moe.moe_layer import MoELayer, MoESubmodules
from megatron.core.transformer.moe.moe_logging import (
    destroy_moe_metrics_tracker,
    get_expert_load_tracker,
)
from megatron.core.transformer.moe.moe_utils import (
    MoEAuxLossAutoScaler,
    fused_topk_with_score_function_supports_qb,
    topk_routing_with_score_function,
)
from megatron.core.transformer.spec_utils import get_submodules
from megatron.core.transformer.transformer_config import TransformerConfig
from tests.unit_tests.test_utilities import Utils

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA (gtest.sh)")

S, H, E, K, BINS = 64, 16, 8, 2, 1000
QB = dict(
    moe_router_load_balancing_type="quantile_balancing",
    moe_router_quantile_balancing_estimation_scope="global_batch",
    moe_router_qb_num_bins=BINS,
    moe_aux_loss_coeff=0.0,
    moe_router_score_function="sigmoid",
)


@pytest.fixture
def model_parallel():
    from megatron.training.initialize import _set_random_seed

    Utils.initialize_model_parallel(1, 1)
    _set_random_seed(seed_=123, data_parallel_random_init=False)
    yield
    ma.set_marker_layout(None)
    cr.set_external_chunk_anchors(None)
    st.set_stepped_routing(None)
    st.get_stepped_stats_tracker().clear()
    get_expert_load_tracker().clear()
    destroy_moe_metrics_tracker()
    MoEAuxLossAutoScaler.main_loss_backward_scale = None
    Utils.destroy_model_parallel()


def _chunk_cfg(C=16, pooling="mean", **kw):
    return TransformerConfig(
        num_layers=1, hidden_size=H, num_attention_heads=4, num_moe_experts=E,
        moe_ffn_hidden_size=16, moe_shared_expert_intermediate_size=16,
        use_cpu_initialization=True, moe_router_topk=K, moe_router_dtype="fp32",
        moe_token_dispatcher_type="alltoall", add_bias_linear=False, moe_chunk_size=C,
        moe_chunk_pooling=pooling, **QB, **kw,
    )


def _router(cfg):
    sub = get_submodules(get_gpt_layer_local_submodules(num_experts=E).mlp)
    assert isinstance(sub, MoESubmodules)
    return cast(cr.ChunkTopKRouter, MoELayer(cfg, sub, layer_number=1).cuda().train().router)


def _ref_hist(pooled_rows, bias, bounds):
    h = torch.zeros(E, BINS, dtype=torch.int32, device="cuda")
    topk_routing_with_score_function(
        pooled_rows, K, score_function="sigmoid", expert_bias=bias, qb_histogram=h,
        qb_bin_bounds=bounds, allow_batch_invariant_sigmoid_topk=False,
    )
    return h


@pytest.mark.parametrize("fusion", [False, True], ids=["unfused", "router_fusion"])
@pytest.mark.parametrize("C,pooling", [(16, "mean"), (1, "last")])
def test_chunk_router_qb_histogram_routed_rows_only(model_parallel, C, pooling, fusion):
    """Training forward: the K3 histogram == the stock QB histogram of the pooled logits of the
    routed rows (shared-only rows left out), also with --moe-router-fusion (the masked
    accumulation takes the unfused path); the routed rows use sigmoid(pooled) + expert_bias;
    the shared-only rows have zero probs."""
    if fusion and not fused_topk_with_score_function_supports_qb:
        pytest.skip("TE without fused QB")
    router = _router(_chunk_cfg(C, pooling, moe_router_fusion=fusion))
    router.expert_bias.copy_(torch.linspace(-0.2, 0.2, E, device="cuda"))
    B = 3
    x = torch.randn(S, B, H, device="cuda")
    probs, rmap = router(x)
    with torch.no_grad():
        raw = x @ router.weight.t().float()
    pooled, shared = cr.pool_routing_logits(raw, C, 0, pooling)
    rows = pooled.reshape(-1, E)[~shared.reshape(-1)]
    ref = _ref_hist(rows, router.expert_bias, router.qb_bin_bounds)
    assert int(router.qb_histogram.sum()) == (S - C) * B * E
    assert torch.equal(router.qb_histogram, ref)
    sel = (torch.sigmoid(rows) + router.expert_bias).topk(K, -1).indices
    ref_map = torch.zeros_like(rows, dtype=torch.bool).scatter_(1, sel, True)
    assert torch.equal(rmap[~shared.reshape(-1)], ref_map)
    sh = shared.reshape(-1)
    assert torch.equal(probs[sh], torch.zeros_like(probs[sh]))
    torch.testing.assert_close(probs[~sh].sum(-1), torch.ones_like(probs[~sh].sum(-1)))
    # gradient reaches the gate through the probs
    (probs * torch.randn_like(probs)).sum().backward()
    assert router.weight.grad is not None and router.weight.grad.abs().sum() > 0


def test_chunk_router_qb_eval_fused_matches_unfused(model_parallel):
    """No-grad / eval forward (Paloma): no histogram; the fused path (if TE has it) routes the same
    as the unfused one."""
    if not fused_topk_with_score_function_supports_qb:
        pytest.skip("TE without fused QB")
    r0 = _router(_chunk_cfg())
    r1 = _router(_chunk_cfg(moe_router_fusion=True))
    r1.weight.data.copy_(r0.weight.data)
    for r in (r0, r1):
        r.expert_bias.copy_(torch.linspace(0.1, -0.1, E, device="cuda"))
        r.eval()
    x = torch.randn(S, 2, H, device="cuda")
    with torch.no_grad():
        p0, m0 = r0(x)
        p1, m1 = r1(x)
    assert torch.equal(m0, m1)
    torch.testing.assert_close(p0, p1)
    assert int(r0.qb_histogram.sum()) == 0 and int(r1.qb_histogram.sum()) == 0


def test_chunk_router_qb_external_anchors(model_parallel):
    """Marker routing: the histogram counts every row with an anchor (real tokens and markers
    1..), not the first marker of each sample."""
    b, s, n = 3, 64, 16
    length = s + s // n
    layout = ma.regular_marker_layout(b, n, s, "cuda", move_last=True)
    anchors = cr.marker_route_prev_anchors(
        layout.is_marker, layout.before, layout.num_real, layout.perm
    )
    cr.set_external_chunk_anchors(anchors)
    router = _router(_chunk_cfg(16, "last", moe_chunk_lead=-1, moe_chunk_external_anchors=True))
    x = torch.randn(length, b, H, device="cuda")
    probs, _ = router(x)
    shared = (anchors < 0).reshape(-1)
    assert int(shared.sum()) == b
    assert int(router.qb_histogram.sum()) == (length - 1) * b * E
    with torch.no_grad():
        raw = x @ router.weight.t().float()
    gathered = raw.gather(0, anchors.clamp(min=0).unsqueeze(-1).expand_as(raw)).reshape(-1, E)
    ref = _ref_hist(gathered[~shared], router.expert_bias, router.qb_bin_bounds)
    assert torch.equal(router.qb_histogram, ref)
    assert torch.equal(probs[shared], torch.zeros_like(probs[shared]))


def _spy_topk(monkeypatch):
    import megatron.core.transformer.moe.router as router_mod

    seen = []
    orig = router_mod.topk_routing_with_score_function

    def spy(*a, **k):
        seen.append((k.get("fused", False), k.get("qb_count_mask") is not None,
                     k.get("qb_histogram") is not None))
        return orig(*a, **k)

    monkeypatch.setattr(router_mod, "topk_routing_with_score_function", spy)
    return seen


def test_qb_fusion_path_selection(model_parallel, monkeypatch):
    """Pins when global-batch QB runs the fused TE router (F6 review M3):
    * token router (no padding mask), router fusion, training: fused, histogram, no count mask;
    * chunk router (shared-only rows masked), router fusion, training: UNFUSED with the count mask;
    * chunk router, eval / no grad: fused, no histogram."""
    if not fused_topk_with_score_function_supports_qb:
        pytest.skip("TE without fused QB")
    seen = _spy_topk(monkeypatch)
    x = torch.randn(S, 2, H, device="cuda")
    tok_cfg = TransformerConfig(
        num_layers=1, hidden_size=H, num_attention_heads=4, num_moe_experts=E,
        moe_ffn_hidden_size=16, moe_shared_expert_intermediate_size=16,
        use_cpu_initialization=True, moe_router_topk=K, moe_router_dtype="fp32",
        moe_token_dispatcher_type="alltoall", add_bias_linear=False, moe_router_fusion=True, **QB,
    )
    sub = get_submodules(get_gpt_layer_local_submodules(num_experts=E).mlp)
    tok = MoELayer(tok_cfg, sub, layer_number=1).cuda().train().router
    assert type(tok).__name__ == "TopKRouter"
    tok(x)
    assert seen == [(True, False, True)]
    seen.clear()
    chunk = _router(_chunk_cfg(16, "mean", moe_router_fusion=True))
    chunk(x)
    assert seen == [(False, True, True)]
    seen.clear()
    chunk.eval()
    with torch.no_grad():
        chunk(x)
    assert seen == [(True, False, False)]


def test_stepped_router_histogram_gate(model_parallel):
    """SteppedRouter._qb_select accumulates the K3 histogram only in a training forward with grad
    (F6 review M4): eval and no-grad leave it untouched; padding segments are not counted."""
    cfg = _stepped_cfg()
    sub = get_submodules(get_gpt_layer_local_submodules(num_experts=E).mlp)
    layer = MoELayer(cfg, sub, layer_number=2).cuda()
    router = layer.router
    assert isinstance(router, st.SteppedRouter)
    ns, b = 4, 2
    logits = torch.randn(ns, b, 2, E, device="cuda")
    st.set_stepped_routing(st.compute_stepped_routing(logits, K, 0.1, SEG))
    x = torch.randn(ns * SEG, b, 64, device="cuda")
    router.eval()
    router(x)
    assert int(router.qb_histogram.sum()) == 0
    router.train()
    with torch.no_grad():
        router(x)
    assert int(router.qb_histogram.sum()) == 0
    router(x)
    assert int(router.qb_histogram.sum()) == ns * b * E
    pad = torch.zeros(ns * SEG, b, dtype=torch.bool, device="cuda")
    pad[:SEG, 0] = True  # the first segment of sample 0 is padding
    router.qb_histogram.zero_()
    router(x, padding_mask=pad)
    assert int(router.qb_histogram.sum()) == (ns * b - 1) * E


def test_chunk_router_qb_bias_update_balances(model_parallel):
    """A few 'global batches' of skewed inputs: the K3 update (finalize_model_grads path) moves
    expert_bias and the max/mean expert load falls toward 1."""
    torch.manual_seed(0)
    router = _router(_chunk_cfg(16, "mean"))
    module = router  # finalize walks modules(); the router is one
    skew = torch.zeros(H, device="cuda")
    skew[:4] = 3.0
    loads = []
    s_big, b = 1024, 8  # 63 x 8 = 504 chunk decisions per batch
    for _ in range(6):
        x = torch.randn(s_big, b, H, device="cuda") + skew
        _, rmap = router(x)
        counts = rmap.view(s_big, b, E)[16:].sum((0, 1)).float()
        loads.append((counts.max() / counts.mean()).item())
        _update_router_expert_bias_with_quantile([module], router.config)
        reset_model_temporary_tensors(router.config, [module])
        assert int(router.qb_histogram.sum()) == 0
    print("chunk QB max/mean per batch:", [f"{v:.2f}" for v in loads])
    assert router.expert_bias.abs().sum() > 0
    assert loads[0] > 1.5 and max(loads[3:]) < 1.25  # K3: ~3 updates (bias, then bounds)


# ---------------------------------------------------------------------------------------------
# Stepped
# ---------------------------------------------------------------------------------------------
SEG = 16


def _stepped_cfg(num_layers=3, n_dense=1, **kw):
    return TransformerConfig(
        num_layers=num_layers, hidden_size=64, num_attention_heads=4, num_query_groups=2,
        kv_channels=16, use_cpu_initialization=True, hidden_dropout=0.0, attention_dropout=0.0,
        add_bias_linear=False, num_moe_experts=E, moe_ffn_hidden_size=32, moe_router_topk=K,
        moe_shared_expert_intermediate_size=48, moe_router_dtype="fp32",
        moe_token_dispatcher_type="alltoall",
        moe_layer_freq=[0] * n_dense + [1] * (num_layers - n_dense), moe_stepped=True,
        moe_stepped_segment_size=SEG, moe_stepped_routed_scale=0.25, **QB, **kw,
    )


def _tiny_gpt(cfg, seq):
    from megatron.core.models.gpt import GPTModel
    from megatron.core.models.gpt.gpt_layer_specs import get_gpt_decoder_block_spec
    from megatron.core.tensor_parallel.random import model_parallel_cuda_manual_seed

    model_parallel_cuda_manual_seed(123)
    spec = get_gpt_decoder_block_spec(cfg, use_transformer_engine=True)
    return GPTModel(
        config=cfg, transformer_layer_spec=spec, vocab_size=512, max_sequence_length=seq,
        position_embedding_type="rope",
    ).cuda()


def _batch(b, s, seed):
    g = torch.Generator().manual_seed(seed)
    tokens = torch.randint(0, 500, (b, s), generator=g)
    return tokens, torch.arange(s).expand(b, -1), g


def _stepped_routers(model):
    return [m for m in model.modules() if isinstance(m, st.SteppedRouter)]


def test_stepped_qb_train_step(model_parallel):
    """Training forward/backward: every SteppedRouter's histogram holds one margin per
    (segment row, expert); each layer's routing map = top-k of sigmoid(generator logits) + its
    expert_bias; the generator gets gradient; no aux / z-loss; the K3 update then moves the
    biases and resets the histograms."""
    cfg = _stepped_cfg()
    b, s = 2, 4 * SEG
    model = _tiny_gpt(cfg, s).train()
    routers = _stepped_routers(model)
    assert len(routers) == 2 and all(r.qb_histogram is not None for r in routers)
    for i, r in enumerate(routers):
        r.expert_bias.copy_(torch.linspace(-0.3, 0.3, E, device="cuda") * (1 - 2 * i))
    maps = {}
    for r in routers:
        orig = r.forward

        def spy(*a, _r=r, _orig=orig, **k):
            out = _orig(*a, **k)
            maps[_r.layer_number] = out[1].detach().clone()
            return out

        r.forward = spy
    tokens, pos, _ = _batch(b, s, 3)
    loss = model(tokens.cuda(), pos.cuda(), None, labels=torch.roll(tokens, -1, 1).cuda())
    loss.float().mean().backward()
    routing = st.get_stepped_routing()
    ns = s // SEG
    for r in routers:
        assert int(r.qb_histogram.sum()) == ns * b * E
        layer = r.layer_number - r.first_moe_layer
        ls = routing.logits[:, :, layer].detach()
        sel = (torch.sigmoid(ls) + r.expert_bias).topk(K, -1).indices  # [ns, b, K]
        seg_map = torch.zeros(ns, b, E, dtype=torch.bool, device="cuda").scatter_(-1, sel, True)
        tok_map = seg_map.repeat_interleave(SEG, 0).reshape(-1, E)
        assert torch.equal(maps[r.layer_number], tok_map)
    g = model.decoder.stepped_generator.weight.grad
    assert g is not None and g.norm() > 0
    before = [r.expert_bias.clone() for r in routers]
    _update_router_expert_bias_with_quantile([model], cfg)
    reset_model_temporary_tensors(cfg, [model])
    for r, b0 in zip(routers, before):
        assert not torch.equal(r.expert_bias, b0)
        assert int(r.qb_histogram.sum()) == 0


def test_stepped_qb_eval_no_histogram_and_causal(model_parallel):
    """Eval (Paloma): no histogram. With nonzero biases, changing the tokens after position t
    keeps the selection of the segments containing tokens <= t and the logits of tokens <= t."""
    b, s = 2, 8 * SEG
    model = _tiny_gpt(_stepped_cfg(num_layers=4, n_dense=2), s).eval()
    routers = _stepped_routers(model)
    for i, r in enumerate(routers):
        r.expert_bias.copy_(torch.randn(E, device="cuda") * 0.2)
    tokens, pos, g = _batch(b, s, 7)
    sels = {}

    def run(t):
        sels.clear()
        for r in routers:
            orig = type(r).forward

            def spy(self_, *a, **k):
                out = orig(self_, *a, **k)
                sels[self_.layer_number] = out[1].detach().clone()
                return out

            r.forward = spy.__get__(r)
        with torch.no_grad():
            out = model(t.cuda(), pos.cuda(), None)
        return out, {k: v.view(s, b, E) for k, v in sels.items()}

    base, base_sel = run(tokens)
    for r in routers:
        assert int(r.qb_histogram.sum()) == 0
    for t_pos in (0, SEG - 1, SEG, 2 * SEG + 5, 8 * SEG - 2):
        pert = tokens.clone()
        pert[:, t_pos + 1 :] = (pert[:, t_pos + 1 :] + 1 + torch.randint(
            0, 400, pert[:, t_pos + 1 :].shape, generator=g)) % 500
        out, sel = run(pert)
        upto = (t_pos // SEG + 1) * SEG
        for k in sel:
            assert torch.equal(sel[k][:upto], base_sel[k][:upto]), (t_pos, k)
        assert (out[:, : t_pos + 1] - base[:, : t_pos + 1]).abs().max() <= 1e-5
