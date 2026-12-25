# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
"""CAPE-MoE wired into MoELayer / TransformerBlock / GPTModel, on one GPU.

(TopKRouter allocates its buffers on CUDA and Utils initializes NCCL, so these do not run on CPU;
the pure functions are tested on CPU in test_cape.py.)
"""
import pytest
import torch

import megatron.core.transformer.moe.router as router_mod
from megatron.core.transformer.moe import cape
from megatron.core.transformer.moe.moe_logging import get_expert_load_tracker
from megatron.core.transformer.moe.moe_utils import MoEAuxLossAutoScaler
from tests.unit_tests.test_utilities import Utils

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")

H, E, K, P, SEG, RH = 64, 16, 2, 4, 16, 24


@pytest.fixture
def model_parallel():
    from megatron.training.initialize import _set_random_seed

    Utils.initialize_model_parallel(1, 1)
    _set_random_seed(seed_=123, data_parallel_random_init=False)
    yield
    cape.clear_cape_routing()
    cape.get_cape_stats_tracker().clear()
    get_expert_load_tracker().clear()
    MoEAuxLossAutoScaler.main_loss_backward_scale = None
    Utils.destroy_model_parallel()


def _config(num_layers=5, n_dense=1, aux=1e-2, z=1e-3, lb="global_aux_loss",
            params_dtype=torch.float32, **kw):
    from megatron.core.transformer.transformer_config import TransformerConfig

    base = dict(
        num_layers=num_layers, hidden_size=H, num_attention_heads=4, num_query_groups=2,
        kv_channels=16, use_cpu_initialization=True, params_dtype=params_dtype,
        hidden_dropout=0.0, attention_dropout=0.0, add_bias_linear=False,
        num_moe_experts=E, moe_ffn_hidden_size=32, moe_router_topk=K,
        moe_shared_expert_intermediate_size=48,
        moe_router_load_balancing_type=lb, moe_aux_loss_coeff=aux,
        moe_z_loss_coeff=z, moe_router_dtype="fp32", moe_token_dispatcher_type="alltoall",
        moe_layer_freq=[0] * n_dense + [1] * (num_layers - n_dense), moe_cape=True,
        moe_cape_segment_size=SEG, moe_cape_pool_size=P, moe_cape_router_hidden=RH,
    )
    base.update(kw)
    return TransformerConfig(**base)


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


def _moe_layer(cfg, layer_number):
    from megatron.core.models.gpt.gpt_layer_specs import get_gpt_layer_local_submodules
    from megatron.core.transformer.moe.moe_layer import MoELayer
    from megatron.core.transformer.spec_utils import get_submodules

    sub = get_submodules(get_gpt_layer_local_submodules(num_experts=E, moe_grouped_gemm=False).mlp)
    return MoELayer(cfg, sub, layer_number=layer_number).cuda().train()


def _stash(layer_number, S, B, seed=0, scale=2.0):
    g = torch.Generator(device="cuda").manual_seed(seed)
    logits = (torch.randn(S, B, 1, E, device="cuda", generator=g) * scale).requires_grad_()
    pool = cape.cape_pools(logits, SEG, P, K, 0.75)
    cape.set_cape_routing(layer_number, cape.CapeLayerRouting(logits[:, :, 0], pool[:, :, 0], SEG))
    return logits, pool[:, :, 0]


# ---------------------------------------------------------------------------------------------
# Structure / parameters
# ---------------------------------------------------------------------------------------------
def test_structure_stage_routers_replace_gates(model_parallel):
    from megatron.core.transformer.moe.moe_layer import MoELayer

    cfg = _config(num_layers=6, n_dense=2, moe_router_skip_muon=True)
    model = _tiny_gpt(cfg, 64)
    names = dict(model.named_parameters())
    for s in (0, 1):
        assert tuple(names[f"decoder.cape_routers.{s}.proj_weight"].shape) == (RH, H)
        assert tuple(names[f"decoder.cape_routers.{s}.heads_weight"].shape) == (2 * E, RH)
        assert tuple(names[f"decoder.cape_routers.{s}.norm_weight"].shape) == (H,)
        assert names[f"decoder.cape_routers.{s}.heads_weight"].use_muon is False
    assert not any(".router." in n for n in names), [n for n in names if ".router." in n]
    moe = [m for m in model.modules() if isinstance(m, MoELayer)]
    assert len(moe) == 4 and all(isinstance(m.router, cape.CapeRouter) for m in moe)
    assert model.decoder.cape_stages == {2: (0, [3, 4]), 4: (1, [5, 6])}
    sd = model.sharded_state_dict()
    for s in (0, 1):
        for w in ("norm_weight", "proj_weight", "heads_weight"):
            assert f"decoder.cape_routers.{s}.{w}" in sd


# ---------------------------------------------------------------------------------------------
# MoE layer output = softmax-weighted sum of the top-k experts inside the pool + shared
# ---------------------------------------------------------------------------------------------
def test_moe_output_is_topk_inside_pool(model_parallel):
    cfg = _config()
    layer = _moe_layer(cfg, 2)
    S, B = 3 * SEG, 2
    x = torch.randn(S, B, H, device="cuda")
    logits, pool = _stash(2, S, B)
    out, _ = layer(x)
    with torch.no_grad():
        flat = logits[:, :, 0].reshape(S * B, E)
        rows = pool.unsqueeze(1).expand(-1, SEG, -1, -1).reshape(S * B, E)
        idx = flat.masked_fill(~rows, float("-inf")).topk(K, dim=-1).indices
        w = torch.zeros(S * B, E, device="cuda").scatter_(
            -1, idx, torch.softmax(flat.gather(-1, idx), -1)
        )
        xf = x.reshape(-1, H)
        ref = layer.shared_experts(x).reshape(-1, H).clone()
        for e, expert in enumerate(layer.experts.local_experts):
            ref += w[:, e : e + 1] * expert(xf)[0]
    # fp32 summation order differs between the grouped dispatcher and this dense loop (GPU run: max abs diff
    # 3.7e-6 on 0.9% of elements); a wrong expert or weight would be off by the output's own magnitude.
    torch.testing.assert_close(out.reshape(-1, H), ref, rtol=1e-4, atol=1e-5)
    assert not ((w > 0) & ~rows).any()


def test_router_rejects_missing_or_stale_routing(model_parallel):
    layer = _moe_layer(_config(), 2)
    x = torch.randn(2 * SEG, 2, H, device="cuda")
    cape.clear_cape_routing()
    with pytest.raises(RuntimeError, match="no CAPE routing"):
        layer(x)
    _stash(2, 2 * SEG, 3)  # batch 3 vs 2
    with pytest.raises(RuntimeError, match="does not match"):
        layer(x)


# ---------------------------------------------------------------------------------------------
# Balancing: z-loss on the full logits, aux loss on the pool-restricted distribution
# ---------------------------------------------------------------------------------------------
def test_z_on_full_logits_aux_on_pool_distribution(model_parallel, monkeypatch):
    seen = {}
    orig_aux, orig_z = router_mod.switch_load_balancing_loss_func, router_mod.z_loss_func

    def aux(*a, **kw):
        seen["probs"] = kw["probs"].detach().clone()
        seen["tpe"] = kw["tokens_per_expert"].detach().clone()
        return orig_aux(*a, **kw)

    def z(logits, coeff, padding_mask=None):
        seen["z_logits"] = logits.detach().clone()
        return orig_z(logits, coeff, padding_mask=padding_mask)

    monkeypatch.setattr(router_mod, "switch_load_balancing_loss_func", aux)
    monkeypatch.setattr(router_mod, "z_loss_func", z)
    layer = _moe_layer(_config(), 2)
    S, B = 3 * SEG, 2
    logits, pool = _stash(2, S, B, seed=1)
    layer(torch.randn(S, B, H, device="cuda"))
    flat = logits.detach()[:, :, 0].reshape(S * B, E)
    rows = pool.unsqueeze(1).expand(-1, SEG, -1, -1).reshape(S * B, E)
    torch.testing.assert_close(seen["z_logits"], flat)  # unmasked
    want = torch.softmax(flat.masked_fill(~rows, float("-inf")), -1)
    torch.testing.assert_close(seen["probs"], want, atol=1e-6, rtol=0)
    assert (seen["probs"][~rows] == 0).all()
    idx = flat.masked_fill(~rows, float("-inf")).topk(K, dim=-1).indices
    counts = torch.zeros(E, device="cuda").scatter_add_(
        0, idx.reshape(-1), torch.ones(idx.numel(), device="cuda")
    )
    torch.testing.assert_close(seen["tpe"].float(), counts)


# ---------------------------------------------------------------------------------------------
# End to end: causality and gradient into the stage routers
# ---------------------------------------------------------------------------------------------
def _batch(b, s, seed):
    g = torch.Generator().manual_seed(seed)
    tokens = torch.randint(0, 500, (b, s), generator=g)
    pos = torch.arange(s).expand(b, -1)
    return tokens, pos, g


@pytest.mark.parametrize("leak", [False, True], ids=["causal", "neg_control_own_segment_mean"])
def test_cape_causal(model_parallel, monkeypatch, leak):
    """Changing the tokens after position t leaves the logits of tokens <= t unchanged. Negative
    control: a history term that averages the segment's OWN tokens leaks its later tokens."""
    b, s = 2, 8 * SEG
    model = _tiny_gpt(_config(num_layers=5, n_dense=1), s).eval()
    if leak:
        orig = cape.cape_pools

        def own_segment(logits, segment_size, pool_size, anchor_topk, history_weight):
            S_, B_, L_, E_ = logits.shape
            p = torch.softmax(logits.detach().float(), -1).view(-1, segment_size, B_, L_, E_)
            idx = p.mean(1).topk(pool_size, dim=-1).indices
            return torch.zeros(p.shape[0], B_, L_, E_, dtype=torch.bool,
                               device=logits.device).scatter_(-1, idx, True)

        monkeypatch.setattr(cape, "cape_pools", own_segment)
        assert orig is not own_segment
    tokens, pos, g = _batch(b, s, 7)

    def run(t):
        with torch.no_grad():
            return model(t.cuda(), pos.cuda(), None)

    base = run(tokens)
    worst, moved = 0.0, float("inf")
    for t_pos in (0, SEG - 1, SEG, 2 * SEG + 5, 5 * SEG + 10, 8 * SEG - 2):
        pert_t = tokens.clone()
        pert_t[:, t_pos + 1 :] = (pert_t[:, t_pos + 1 :] + 1 + torch.randint(
            0, 400, pert_t[:, t_pos + 1 :].shape, generator=g)) % 500
        out = run(pert_t)
        worst = max(worst, (out[:, : t_pos + 1] - base[:, : t_pos + 1]).abs().max().item())
        moved = min(moved, (out[:, t_pos + 1 :] - base[:, t_pos + 1 :]).abs().max().item())
    print(f"leak={leak}: logits <= t max abs {worst:.2e}, > t min {moved:.2e}")
    assert moved > 1e-2
    if leak:
        assert worst > 1e-3
    else:
        assert worst <= 1e-5


@pytest.mark.parametrize("which", ["lm_only", "aux_only", "z_only", "lm_only_grouped_permute_fusion"])
def test_stage_routers_get_grad(model_parallel, which):
    """LM loss alone, the aux loss alone and the z-loss alone each send gradient into BOTH stage
    routers. The last case runs the preset flags (grouped GEMM + permute fusion)."""
    key = which.replace("_grouped_permute_fusion", "")
    aux, z = {"lm_only": (0.0, None), "aux_only": (1e-2, None), "z_only": (0.0, 1e-3)}[key]
    lb = "global_aux_loss" if aux > 0 else "none"
    kw = dict(moe_grouped_gemm=True, moe_permute_fusion=True) if key != which else {}
    cfg = _config(num_layers=5, n_dense=1, aux=aux, z=z, lb=lb, **kw)
    b, s = 2, 4 * SEG
    model = _tiny_gpt(cfg, s).train()
    tokens, pos, _ = _batch(b, s, 3)
    labels = torch.roll(tokens, -1, 1)
    loss = model(tokens.cuda(), pos.cuda(), None, labels=labels.cuda()).float().mean()
    if key != "lm_only":
        loss = loss * 0.0
    loss.backward()
    for r in model.decoder.cape_routers:
        for w in (r.proj_weight, r.heads_weight):
            assert w.grad is not None and torch.isfinite(w.grad).all()
            assert w.grad.abs().sum() > 0, which


def test_stats_recorded_in_training_only(model_parallel):
    b, s = 2, 4 * SEG
    model = _tiny_gpt(_config(), s)
    tokens, pos, _ = _batch(b, s, 3)
    tracker = cape.get_cape_stats_tracker()
    tracker.clear()
    model.eval()
    with torch.no_grad():
        model(tokens.cuda(), pos.cuda(), None)
    assert tracker.report(1) == ""
    model.train()
    model(tokens.cuda(), pos.cuda(), None, labels=tokens.cuda())
    line = tracker.report(1)
    assert "pool_reuse" in line and "out_of_pool_mass" in line


# ---------------------------------------------------------------------------------------------
# Quantile Balancing (K3, global batch) mode
# ---------------------------------------------------------------------------------------------
def _qb_config(**kw):
    return _config(
        aux=0.0, z=None, lb="quantile_balancing",
        moe_router_quantile_balancing_estimation_scope="global_batch",
        moe_router_score_function="sigmoid", **kw,
    )


def test_qb_moe_output_is_biased_topk_inside_biased_pool(model_parallel):
    """Layer output = sum over the top-k of sigmoid(z) + bias inside the (biased) pool, weighted
    by the selected sigmoid scores normalized to 1, + shared. One margin per (token, expert)."""
    cfg = _qb_config()
    layer = _moe_layer(cfg, 2)
    router = layer.router
    assert isinstance(router, cape.CapeRouter) and router.qb_histogram is not None
    router.expert_bias.copy_(torch.linspace(-0.4, 0.4, E, device="cuda"))
    S, B = 3 * SEG, 2
    x = torch.randn(S, B, H, device="cuda")
    g = torch.Generator(device="cuda").manual_seed(0)
    logits = (torch.randn(S, B, 1, E, device="cuda", generator=g) * 2.0).requires_grad_()
    pool, margin = cape.cape_pools(
        logits, SEG, P, K, 0.75, expert_bias=router.expert_bias[None], return_margin=True
    )
    cape.set_cape_routing(
        2, cape.CapeLayerRouting(logits[:, :, 0], pool[:, :, 0], SEG, margin[:, :, 0])
    )
    out, _ = layer(x)
    assert int(router.qb_histogram.sum()) == S * B * E
    with torch.no_grad():
        flat = torch.sigmoid(logits[:, :, 0].reshape(S * B, E))
        rows = pool[:, :, 0].unsqueeze(1).expand(-1, SEG, -1, -1).reshape(S * B, E)
        idx = (flat + router.expert_bias).masked_fill(~rows, float("-inf")).topk(K, -1).indices
        sel = flat.gather(-1, idx)
        w = torch.zeros(S * B, E, device="cuda").scatter_(-1, idx, sel / sel.sum(-1, keepdim=True))
        xf = x.reshape(-1, H)
        ref = layer.shared_experts(x).reshape(-1, H).clone()
        for e, expert in enumerate(layer.experts.local_experts):
            ref += w[:, e : e + 1] * expert(xf)[0]
    torch.testing.assert_close(out.reshape(-1, H), ref, rtol=1e-4, atol=1e-5)
    out.float().sum().backward()
    assert logits.grad is not None and logits.grad.abs().sum() > 0
    # eval: same routing rule, nothing recorded
    router.qb_histogram.zero_()
    layer.eval()
    cape.set_cape_routing(
        2, cape.CapeLayerRouting(logits[:, :, 0], pool[:, :, 0], SEG, margin[:, :, 0])
    )
    with torch.no_grad():
        out_eval, _ = layer(x)
    assert int(router.qb_histogram.sum()) == 0
    torch.testing.assert_close(out_eval.reshape(-1, H), ref, rtol=1e-4, atol=1e-5)


def test_qb_train_step_and_bias_update(model_parallel):
    """Tiny GPT, training forward/backward: every CapeRouter holds one margin per (token row,
    expert); both stage routers get gradient from the LM loss; there is no aux / z-loss; the K3
    update (finalize_model_grads path) moves every bias and the reset clears the histograms."""
    from megatron.core.distributed.finalize_model_grads import (
        _update_router_expert_bias_with_quantile,
        reset_model_temporary_tensors,
    )
    from megatron.core.transformer.moe.moe_logging import get_moe_metrics_tracker

    cfg = _qb_config(num_layers=5, n_dense=1)
    b, s = 2, 4 * SEG
    model = _tiny_gpt(cfg, s).train()
    routers = [m for m in model.modules() if isinstance(m, cape.CapeRouter)]
    assert len(routers) == 4 and all(r.qb_histogram is not None for r in routers)
    assert all(r.global_tokens_per_expert is None for r in routers)
    get_moe_metrics_tracker().clear()
    tokens, pos, _ = _batch(b, s, 3)
    loss = model(tokens.cuda(), pos.cuda(), None, labels=torch.roll(tokens, -1, 1).cuda())
    loss.float().mean().backward()
    metrics = get_moe_metrics_tracker().metrics
    # tracker.clear() keeps entries (zeroed), so earlier tests can leave the names: check the values.
    assert not any(("z_loss" in k or "load_balancing" in k) and bool(e.values.abs().sum() > 0) for k, e in metrics.items()), list(metrics)
    for r in routers:
        assert int(r.qb_histogram.sum()) == s * b * E
        assert (r.qb_histogram.sum(1) == s * b).all()
    for sr in model.decoder.cape_routers:
        for w in (sr.proj_weight, sr.heads_weight):
            assert w.grad is not None and torch.isfinite(w.grad).all() and w.grad.abs().sum() > 0
    before = [r.expert_bias.clone() for r in routers]
    _update_router_expert_bias_with_quantile([model], cfg)
    reset_model_temporary_tensors(cfg, [model])
    for r, b0 in zip(routers, before):
        assert not torch.equal(r.expert_bias, b0)
        assert int(r.qb_histogram.sum()) == 0
    # second step with non-zero biases runs (pools now depend on the biases)
    model.zero_grad()
    loss = model(tokens.cuda(), pos.cuda(), None, labels=torch.roll(tokens, -1, 1).cuda())
    loss.float().mean().backward()
    assert torch.isfinite(loss).all()
