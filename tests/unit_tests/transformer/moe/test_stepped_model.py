# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
"""Stepped MoE (D2) wired into MoELayer / TransformerBlock / GPTModel, on one GPU:

    GPUS=1 research/runs/tools/gtest.sh python -m pytest \
        tests/unit_tests/transformer/moe/test_stepped_model.py -q

(TopKRouter allocates its buffers on CUDA and Utils initializes NCCL, so these do not run on CPU;
the pure functions are tested on CPU in test_stepped.py.)
"""
import pytest
import torch

import megatron.core.transformer.moe.router as router_mod
from megatron.core.transformer.moe import stepped as st
from megatron.core.transformer.moe.moe_logging import get_expert_load_tracker
from megatron.core.transformer.moe.moe_utils import MoEAuxLossAutoScaler
from tests.unit_tests.test_utilities import Utils

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA (gtest.sh)")

H, E, K, SEG = 64, 8, 2, 16


@pytest.fixture
def model_parallel():
    from megatron.training.initialize import _set_random_seed

    Utils.initialize_model_parallel(1, 1)
    _set_random_seed(seed_=123, data_parallel_random_init=False)
    yield
    st.set_stepped_routing(None)
    st.get_stepped_stats_tracker().clear()
    get_expert_load_tracker().clear()
    MoEAuxLossAutoScaler.main_loss_backward_scale = None
    Utils.destroy_model_parallel()


def _config(num_layers=3, n_dense=1, aux=1e-2, z=1e-3, lb="global_aux_loss",
            params_dtype=torch.float32, **kw):
    from megatron.core.transformer.transformer_config import TransformerConfig

    return TransformerConfig(
        num_layers=num_layers, hidden_size=H, num_attention_heads=4, num_query_groups=2,
        kv_channels=16, use_cpu_initialization=True, params_dtype=params_dtype,
        hidden_dropout=0.0, attention_dropout=0.0, add_bias_linear=False,
        num_moe_experts=E, moe_ffn_hidden_size=32, moe_router_topk=K,
        moe_shared_expert_intermediate_size=48,
        moe_router_load_balancing_type=lb, moe_aux_loss_coeff=aux,
        moe_z_loss_coeff=z, moe_router_dtype="fp32", moe_token_dispatcher_type="alltoall",
        moe_layer_freq=[0] * n_dense + [1] * (num_layers - n_dense), moe_stepped=True,
        moe_stepped_segment_size=SEG, **kw,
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


# ---------------------------------------------------------------------------------------------
# Structure / parameters
# ---------------------------------------------------------------------------------------------
def test_structure_generator_replaces_gates(model_parallel):
    from megatron.core.transformer.moe.moe_layer import MoELayer

    cfg = _config(num_layers=4, n_dense=2, moe_router_skip_muon=True)
    model = _tiny_gpt(cfg, 64)
    names = dict(model.named_parameters())
    gen = names["decoder.stepped_generator.weight"]
    assert tuple(gen.shape) == (2 * E, H)
    assert getattr(gen, "use_muon", True) is False  # router treatment (skip muon)
    assert not any("router" in n for n in names), [n for n in names if "router" in n]
    assert "experts" not in "decoder.stepped_generator.weight"
    moe = [m for m in model.modules() if isinstance(m, MoELayer)]
    assert len(moe) == 2 and all(isinstance(m.router, st.SteppedRouter) for m in moe)
    assert model.decoder.stepped_after_layer == 2
    # the generator is in the distributed checkpoint
    sd = model.sharded_state_dict()
    assert "decoder.stepped_generator.weight" in sd


# ---------------------------------------------------------------------------------------------
# MoE layer output = unweighted sum of the selected experts + shared
# ---------------------------------------------------------------------------------------------
def _moe_layer(cfg, layer_number):
    from megatron.core.models.gpt.gpt_layer_specs import get_gpt_layer_local_submodules
    from megatron.core.transformer.moe.moe_layer import MoELayer
    from megatron.core.transformer.spec_utils import get_submodules

    sub = get_submodules(get_gpt_layer_local_submodules(num_experts=E, moe_grouped_gemm=False).mlp)
    return MoELayer(cfg, sub, layer_number=layer_number).cuda().train()


@pytest.mark.parametrize("layer_number", [2, 3])
def test_moe_output_is_unweighted_sum(model_parallel, layer_number):
    cfg = _config()
    layer = _moe_layer(cfg, layer_number)
    S, B = 4 * SEG, 3
    x = torch.randn(S, B, H, device="cuda")
    logits = (torch.randn(S // SEG, B, 2, E, device="cuda") * 2).requires_grad_()
    r = st.compute_stepped_routing(logits, K, 0.1, SEG)
    st.set_stepped_routing(r)
    out, _ = layer(x)
    probs, rmap, _, _ = st.stepped_layer_route(r, layer_number - 2, E)
    assert torch.equal(probs.detach(), rmap.float())
    with torch.no_grad():
        xf = x.reshape(-1, H)
        ref = layer.shared_experts(x).reshape(-1, H).clone()
        for e, expert in enumerate(layer.experts.local_experts):
            ye = expert(xf)[0]
            ref += rmap[:, e : e + 1].float() * ye
        # the weighted (λ) sum is different: the weights are really not used
        weighted = layer.shared_experts(x).reshape(-1, H).clone()
        lam_tok = st._expand_segments(r.lam[:, :, layer_number - 2], SEG)
        for e, expert in enumerate(layer.experts.local_experts):
            weighted += (rmap[:, e] * lam_tok[:, e])[:, None] * expert(xf)[0]
    got = out.reshape(-1, H)
    torch.testing.assert_close(got, ref, rtol=0, atol=2e-6)
    assert (got - weighted).abs().max().item() > 1e-4
    # the routed experts are selected per segment: identical rows within a segment
    assert torch.equal(rmap.view(S // SEG, SEG, B, E)[:, :1].expand(-1, SEG, -1, -1),
                       rmap.view(S // SEG, SEG, B, E))


def _te_grouped_moe_layer(cfg, layer_number):
    """The preset expert path: TE spec, TEGroupedMLP (grouped GEMM) + permute fusion."""
    from megatron.core.models.gpt.gpt_layer_specs import get_gpt_layer_with_transformer_engine_spec
    from megatron.core.transformer.moe.moe_layer import MoELayer
    from megatron.core.transformer.spec_utils import get_submodules

    sub = get_submodules(
        get_gpt_layer_with_transformer_engine_spec(
            num_experts=E, moe_grouped_gemm=True
        ).submodules.mlp
    )
    return MoELayer(cfg, sub, layer_number=layer_number).cuda().train()


@pytest.mark.parametrize("scale", [1.0, 0.25])
def test_moe_output_is_unweighted_sum_grouped_permute_fusion(model_parallel, monkeypatch, scale):
    """Preset path (TEGroupedMLP + permute fusion): the experts receive permuted probs that are
    exactly ``moe_stepped_routed_scale`` (1.0 = paper), and the output is shared + scale x the
    plain sum of the selected experts' outputs (expert outputs f_e recovered at scale 1.0 from
    pair runs of the same layer: o(a,b) = shared + f_a + f_b)."""
    cfg = _config(moe_grouped_gemm=True, moe_permute_fusion=True)
    layer = _te_grouped_moe_layer(cfg, 2)
    assert type(layer.experts).__name__ == "TEGroupedMLP"
    S, B = 2 * SEG, 2
    x = torch.randn(S, B, H, device="cuda")
    seen = []
    orig = layer.experts.forward

    def spy(dispatched, tokens_per_expert, permuted_probs, *a, **kw):
        seen.append(permuted_probs.detach().clone())
        return orig(dispatched, tokens_per_expert, permuted_probs, *a, **kw)

    monkeypatch.setattr(layer.experts, "forward", spy)
    ns = S // SEG

    def run(idx):
        lam = torch.rand(ns, B, 2, E, device="cuda").requires_grad_()
        st.set_stepped_routing(st.SteppedRouting(
            logits=lam.detach(), lam=lam, idx=idx, eps=torch.tensor(0.1), segment_size=SEG))
        with torch.no_grad():
            out, _ = layer(x)
        return out.reshape(-1, H)

    def pair(a, b):
        idx = torch.tensor([a, b], device="cuda").expand(ns, B, 2, K).contiguous()
        return run(idx)

    with torch.no_grad():
        shared = layer.shared_experts(x).reshape(-1, H)
    f = []
    for e in range(E):
        a, b = (e + 1) % E, (e + 2) % E
        f.append((pair(e, a) + pair(e, b) - pair(a, b) - shared) / 2)  # o(x,y) = sh + f_x + f_y
    g = torch.Generator(device="cuda").manual_seed(5)
    idx = torch.rand(ns, B, 2, E, device="cuda", generator=g).topk(K, -1).indices
    seen.clear()
    monkeypatch.setattr(cfg, "moe_stepped_routed_scale", scale)
    got = run(idx)
    assert len(seen) == 1 and seen[0].numel() > 0
    # the dispatcher multiplies by exactly the routed scale (1.0 = no routing weights)
    assert torch.equal(seen[0], torch.full_like(seen[0], scale))
    sel = torch.zeros(ns, B, 2, E, dtype=torch.bool, device="cuda").scatter_(-1, idx, True)
    rmap = st._expand_segments(sel[:, :, 0], SEG)
    ref = shared + scale * sum(rmap[:, e : e + 1].float() * f[e] for e in range(E))
    mag = (got - shared).abs().max().item()
    err = (got - ref).abs().max().item()
    print(f"grouped unweighted sum x{scale}: max err {err:.2e} (routed output {mag:.2e})")
    assert mag > 1e-3 and err <= 1e-6


def test_router_rejects_missing_or_stale_routing(model_parallel):
    layer = _moe_layer(_config(), 2)
    x = torch.randn(2 * SEG, 2, H, device="cuda")
    st.set_stepped_routing(None)
    with pytest.raises(RuntimeError, match="no Stepped routing"):
        layer(x)
    logits = torch.randn(2, 3, 2, E, device="cuda")  # batch 3 vs 2
    st.set_stepped_routing(st.compute_stepped_routing(logits, K, 0.1, SEG))
    with pytest.raises(RuntimeError, match="does not match"):
        layer(x)


# ---------------------------------------------------------------------------------------------
# Balancing: aux uses λ/k (and the selection counts), z-loss on the generator logits
# ---------------------------------------------------------------------------------------------
def test_aux_uses_lambda_over_k_and_z_on_generator_logits(model_parallel, monkeypatch):
    seen = {}
    orig_aux, orig_z = router_mod.switch_load_balancing_loss_func, st.z_loss_func

    def aux(*a, **kw):
        seen["probs"] = kw["probs"].detach().clone()
        seen["tpe"] = kw["tokens_per_expert"].detach().clone()
        seen["T"] = kw["total_num_tokens"]
        return orig_aux(*a, **kw)

    def z(logits, coeff, padding_mask=None):
        seen["z_logits"] = logits.detach().clone()
        return orig_z(logits, coeff, padding_mask=padding_mask)

    monkeypatch.setattr(router_mod, "switch_load_balancing_loss_func", aux)
    monkeypatch.setattr(st, "z_loss_func", z)
    layer = _moe_layer(_config(), 3)
    S, B = 3 * SEG, 2
    logits = (torch.randn(S // SEG, B, 2, E, device="cuda")).requires_grad_()
    r = st.compute_stepped_routing(logits, K, 0.1, SEG)
    st.set_stepped_routing(r)
    layer(torch.randn(S, B, H, device="cuda"))
    lam_tok = st._expand_segments(r.lam[:, :, 1], SEG).detach()
    torch.testing.assert_close(seen["probs"], lam_tok / K)
    assert torch.allclose(seen["probs"].sum(-1), torch.ones(S * B, device="cuda"), atol=1e-4)
    _, rmap, _, _ = st.stepped_layer_route(r, 1, E)
    torch.testing.assert_close(seen["tpe"].float(), rmap.sum(0).float())
    assert int(seen["T"]) == S * B
    torch.testing.assert_close(seen["z_logits"], logits.detach()[:, :, 1].reshape(-1, E))


# ---------------------------------------------------------------------------------------------
# End to end: causality and gradient into the generator
# ---------------------------------------------------------------------------------------------
def _batch(b, s, seed):
    g = torch.Generator().manual_seed(seed)
    tokens = torch.randint(0, 500, (b, s), generator=g)
    pos = torch.arange(s).expand(b, -1)
    return tokens, pos, g


@pytest.mark.parametrize("leak", [False, True], ids=["first_token", "neg_control_last_token"])
def test_stepped_causal(model_parallel, monkeypatch, leak):
    """Changing the tokens after position t leaves the masks of the segments containing tokens
    <= t and the logits of tokens <= t unchanged. Negative control: a generator reading the LAST
    token of the segment leaks the segment's later tokens."""
    b, s = 2, 8 * SEG
    model = _tiny_gpt(_config(num_layers=4, n_dense=2), s).eval()
    if leak:
        gen = model.decoder.stepped_generator
        import torch.nn.functional as F

        def last_token(hidden):
            S_, B_, _ = hidden.shape
            out = F.linear(hidden[SEG - 1 :: SEG].float(), gen.weight.float())
            return out.view(S_ // SEG, B_, gen.num_moe_layers, gen.num_experts)

        monkeypatch.setattr(gen, "forward", last_token)
    tokens, pos, g = _batch(b, s, 7)

    def run(t):
        with torch.no_grad():
            out = model(t.cuda(), pos.cuda(), None)
        return out, st.get_stepped_routing().idx.clone()

    base, base_idx = run(tokens)
    worst, moved = 0.0, float("inf")
    idx_same = True
    for t_pos in (0, SEG - 1, SEG, 2 * SEG + 5, 5 * SEG + 10, 8 * SEG - 2):
        pert_t = tokens.clone()
        pert_t[:, t_pos + 1 :] = (pert_t[:, t_pos + 1 :] + 1 + torch.randint(
            0, 400, pert_t[:, t_pos + 1 :].shape, generator=g)) % 500
        out, idx = run(pert_t)
        nseg = t_pos // SEG + 1
        idx_same &= torch.equal(idx[:nseg], base_idx[:nseg])
        worst = max(worst, (out[:, : t_pos + 1] - base[:, : t_pos + 1]).abs().max().item())
        moved = min(moved, (out[:, t_pos + 1 :] - base[:, t_pos + 1 :]).abs().max().item())
    print(f"leak={leak}: logits <= t max abs {worst:.2e}, > t min {moved:.2e}, idx same {idx_same}")
    assert moved > 1e-2
    if leak:
        assert worst > 1e-3 and not idx_same
    else:
        assert idx_same and worst <= 1e-5


@pytest.mark.parametrize(
    "which", ["lm_only", "aux_only", "z_only", "lm_only_grouped_permute_fusion"]
)
def test_generator_gets_grad(model_parallel, which):
    """LM loss alone (aux = z = 0) sends gradient into the generator (straight-through path);
    so do the aux loss alone and the z-loss alone (with the LM loss zeroed). The last case runs
    the preset flags (grouped GEMM + permute fusion); all cases use the TE block spec, whose
    experts are TEGroupedMLP as in the presets."""
    key = which.replace("_grouped_permute_fusion", "")
    aux, z = {"lm_only": (0.0, None), "aux_only": (1e-2, None), "z_only": (0.0, 1e-3)}[key]
    lb = "global_aux_loss" if aux > 0 else "none"
    kw = dict(moe_grouped_gemm=True, moe_permute_fusion=True) if key != which else {}
    cfg = _config(num_layers=3, n_dense=1, aux=aux, z=z, lb=lb, **kw)
    b, s = 2, 4 * SEG
    model = _tiny_gpt(cfg, s).train()
    from megatron.core.transformer.moe.moe_layer import MoELayer

    expert_cls = {type(m.experts).__name__ for m in model.modules() if isinstance(m, MoELayer)}
    print(which, "experts", expert_cls)
    assert expert_cls == {"TEGroupedMLP"}  # the TE block spec (as the presets) is always grouped
    tokens, pos, _ = _batch(b, s, 3)
    labels = torch.roll(tokens, -1, 1)
    loss = model(tokens.cuda(), pos.cuda(), None, labels=labels.cuda())
    loss = loss.float().mean()
    if key != "lm_only":
        loss = loss * 0.0
    loss.backward()
    g = model.decoder.stepped_generator.weight.grad
    assert g is not None
    print(which, "generator grad norm", g.norm().item())
    assert torch.isfinite(g).all() and g.norm().item() > 1e-8
    # stats were recorded for TensorBoard
    tr = st.get_stepped_stats_tracker()
    assert tr._count == 1
    std, eps, frozen = (tr._sums / tr._count).tolist()
    assert std > 0 and eps == pytest.approx(max(0.1 * std, 1e-4), rel=1e-4) and 0 <= frozen <= 1


# ---------------------------------------------------------------------------------------------
# Optimizer: MuonH treats the generator per MoE layer (one [E, H] block each), like the routers
# ---------------------------------------------------------------------------------------------
@pytest.mark.parametrize("split", [True, False], ids=["per_layer", "neg_control_whole_matrix"])
def test_muonh_generator_per_layer_blocks(split, monkeypatch):
    """Run path (bf16, layer-wise distributed MuonH): the generator tensor MuonH steps carries
    hyperball_head_split = (0, E), gets one radius per MoE layer, and after steps every [E, H]
    block keeps its own norm. Negative control: without the tag (whole-matrix hyperball) the
    block norms drift."""
    from megatron.core.distributed import DistributedDataParallelConfig
    from megatron.core.optimizer import get_megatron_optimizer
    from megatron.core.optimizer.muonh import TensorParallelMuonH
    from megatron.training.training import wrap_model_chunks_with_ddp
    from tests.unit_tests.optimizer.test_muonh import _recipe_config

    import megatron.core.transformer.moe.moe_logging as moe_logging

    # The global MoE metrics tracker keeps entries sized by the first model's num_layers (3 in
    # earlier tests); this model has 4 layers, so start from a fresh tracker.
    monkeypatch.setattr(moe_logging, "_MOE_METRICS_TRACKER", None)
    Utils.initialize_model_parallel(1, 1)
    try:
        cfg = _config(num_layers=4, n_dense=1, bf16=True, params_dtype=torch.bfloat16,
                      moe_grouped_gemm=True)
        seq = 2 * SEG
        model = _tiny_gpt(cfg, seq)
        if not split:
            del model.decoder.stepped_generator.weight.hyperball_head_split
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

        n_moe = 3
        shape = (n_moe * E, H)

        def gen_tensors():
            out = []
            for m in walk(opt):
                if isinstance(m, TensorParallelMuonH):
                    for g in m.param_groups:
                        out += [(m, t) for t in g["params"] if tuple(t.shape) == shape]
            return out

        found = gen_tensors()
        assert len(found) == 1, [tuple(t.shape) for _, t in found]
        m, t = found[0]
        assert getattr(t, "hyperball_head_split", None) == ((0, E) if split else None)
        before = t.detach().float().view(n_moe, E, H).norm(dim=(1, 2)).clone()
        for step in range(3):
            tokens = torch.randint(0, 500, (2, seq), device="cuda")
            pos = torch.arange(seq, device="cuda").unsqueeze(0).expand(2, -1)
            ddp_model.zero_grad_buffer()
            opt.zero_grad()
            out = ddp_model(tokens, pos, None, labels=tokens)
            out.float().mean().backward()
            ddp_model.finish_grad_sync()
            ok, _, _ = opt.step()
            assert ok
        r = m.get_hyperball_radius(t)
        after = t.detach().float().view(n_moe, E, H).norm(dim=(1, 2))
        drift = ((after - before).abs() / before).max().item()
        print(f"split={split} block norms before {before.tolist()} after {after.tolist()} "
              f"max rel drift {drift:.2e}")
        if split:
            assert r is not None and r.numel() == n_moe, r
            torch.testing.assert_close(r.float(), before, rtol=1e-5, atol=0)
            assert drift <= 1e-6
        else:
            assert r is not None and r.numel() == 1, r
            assert drift > 1e-5  # ~1e-4 after 3 steps at lr 5e-3 vs ~1e-7 split
    finally:
        Utils.destroy_model_parallel()
