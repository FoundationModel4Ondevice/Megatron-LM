# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Ours (C3): <chunk> marker routing (route prev) on one GPU.

    GPUS=1 research/runs/tools/gtest.sh python -m pytest \
        tests/unit_tests/transformer/moe/test_ours_causal.py -q

* ``ChunkTopKRouter`` with external anchors: the first marker of each sample (anchor -1) is
  shared-only (zero probs, round-robin experts, out of aux / z-loss / expert-load statistics);
  every other row, marker rows included, counts (Galvatron route_prev_01: no padding mask on the
  regular split layout).
* ``test_ours_causal``: a tiny 2-layer MoE GPTModel with hidden markers (TE split attention, XSA,
  RoPE from position ids) routed by the markers; changing the real tokens after position ``t``
  leaves the logits of the real tokens ``<= t`` unchanged. Negative control: routing chunk ``k``
  by marker ``k + 1`` (which has read chunk ``k``) makes the same check fail.
"""
from typing import cast

import pytest
import torch

import megatron.core.transformer.moe.router as router_mod
from megatron.core.transformer import marker_attention as ma
from megatron.core.transformer.moe import chunk_router as cr
from megatron.core.transformer.moe.moe_logging import get_expert_load_tracker
from megatron.core.transformer.moe.moe_utils import MoEAuxLossAutoScaler
from megatron.core.transformer.moe.router import TopKRouter
from megatron.training.chunk_markers import insert_regular_chunk_markers
from tests.unit_tests.transformer.moe.test_chunk_topk_router import _Spy, _config, _layer
from tests.unit_tests.test_utilities import Utils

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA (gtest.sh)")

H, E, K = 16, 8, 2


@pytest.fixture
def model_parallel():
    from megatron.training.initialize import _set_random_seed

    Utils.initialize_model_parallel(1, 1)
    _set_random_seed(seed_=123, data_parallel_random_init=False)
    yield
    ma.set_marker_layout(None)
    cr.set_external_chunk_anchors(None)
    MoEAuxLossAutoScaler.main_loss_backward_scale = None
    Utils.destroy_model_parallel()


def _ext_config(**kw):
    return _config(16, "last", moe_chunk_lead=-1, moe_chunk_external_anchors=True,
                   shared=kw.pop("shared", None), **kw)


def _anchors(b, s, n, move_last):
    layout = ma.regular_marker_layout(b, n, s, "cuda", move_last=move_last)
    return layout, cr.marker_route_prev_anchors(layout.is_marker, layout.before, layout.num_real,
                                                layout.perm)


@pytest.mark.parametrize("move_last", [False, True], ids=["interleaved", "move_last"])
def test_external_router_stats_and_shared_only(model_parallel, monkeypatch, move_last):
    """aux + z-loss == stock routing on the gathered anchor logits of every row except the b
    first-marker rows; those rows get zero probs and k round-robin experts; the first-MoE-layer
    load metric counts the others."""
    b, s, n = 3, 64, 16
    length = s + s // n
    layout, anchors = _anchors(b, s, n, move_last)
    cr.set_external_chunk_anchors(anchors)
    spy = _Spy(monkeypatch)
    recorded = []
    tracker = get_expert_load_tracker()
    monkeypatch.setattr(tracker, "record", lambda counts, group=None: recorded.append(counts))
    router = cast(cr.ChunkTopKRouter, _layer(_ext_config(moe_log_expert_load=True)).router)
    x = torch.randn(length, b, H, device="cuda")
    probs, rmap = router(x)
    aux_c, z_c = spy.pop()

    shared = (anchors < 0).reshape(-1)
    assert shared.sum().item() == b
    assert torch.equal(probs[shared], torch.zeros_like(probs[shared]))
    assert rmap[shared].sum(1).eq(K).all()
    assert probs[~shared].gt(0).sum(1).eq(K).all()
    assert len(recorded) == 1 and int(recorded[0].sum()) == (length - 1) * b * K

    stock = cast(TopKRouter, _layer(_config(None)).router)
    stock.weight.data.copy_(router.weight.data)
    with torch.no_grad():
        raw = x @ router.weight.t().float()  # [L, b, E]
    gathered = raw.gather(0, anchors.clamp(min=0).unsqueeze(-1).expand_as(raw))
    stock.routing(gathered.reshape(-1, E)[~shared].contiguous())
    aux_ref, z_ref = spy.pop()
    torch.testing.assert_close(aux_c, aux_ref)
    torch.testing.assert_close(z_c, z_ref)
    # every routed row uses the experts of its anchor row's logits
    top = gathered.reshape(-1, E).topk(K, dim=-1).indices
    ref_map = torch.zeros_like(rmap).scatter_(1, top, True)
    assert torch.equal(rmap[~shared], ref_map[~shared])


def test_external_router_rejects_missing_or_stale_anchors(model_parallel):
    router = _layer(_ext_config()).router
    x = torch.randn(80, 2, H, device="cuda")
    cr.set_external_chunk_anchors(None)
    with pytest.raises(RuntimeError, match="external chunk anchors"):
        router(x)
    cr.set_external_chunk_anchors(_anchors(3, 64, 16, True)[1])  # batch 3, input batch 2
    with pytest.raises(RuntimeError, match="do not match"):
        router(x)


# ------------------------------------------------------------------------------------------------
# End to end: tiny MoE GPTModel, hidden markers, marker routing
# ------------------------------------------------------------------------------------------------


def _tiny_moe_gpt(length):
    from megatron.core.models.gpt import GPTModel
    from megatron.core.models.gpt.gpt_layer_specs import get_gpt_layer_with_transformer_engine_spec
    from megatron.core.tensor_parallel.random import model_parallel_cuda_manual_seed
    from megatron.core.transformer.transformer_config import TransformerConfig

    model_parallel_cuda_manual_seed(123)
    cfg = TransformerConfig(
        num_layers=2, hidden_size=128, num_attention_heads=4, num_query_groups=2, kv_channels=32,
        use_cpu_initialization=True, params_dtype=torch.float32,
        hidden_dropout=0.0, attention_dropout=0.0, qk_layernorm=True, exclusive_self_attention=True,
        add_bias_linear=False, num_moe_experts=E, moe_ffn_hidden_size=64, moe_router_topk=K,
        moe_shared_expert_intermediate_size=64, moe_router_load_balancing_type="global_aux_loss",
        moe_aux_loss_coeff=1e-2, moe_z_loss_coeff=1e-3, moe_router_dtype="fp32",
        moe_token_dispatcher_type="alltoall", moe_chunk_size=16, moe_chunk_lead=-1,
        moe_chunk_pooling="last", moe_chunk_external_anchors=True, rope_from_position_ids=True,
    )
    spec = get_gpt_layer_with_transformer_engine_spec(num_experts=E, qk_layernorm=True)
    model = GPTModel(
        config=cfg, transformer_layer_spec=spec, vocab_size=1024, max_sequence_length=length,
        position_embedding_type="rope",
    ).cuda().eval()
    return model


def _shift_to_next_marker(anchors, layout):
    """Negative control: real tokens of chunk k routed by marker k + 1 (the last chunk keeps
    marker k). Marker k + 1 has read chunk k, so this leaks the chunk's later tokens."""
    rows_marker = layout.is_marker[0].nonzero()[:, 0]
    nxt = anchors.clone()
    for k in range(len(rows_marker) - 1):
        nxt[anchors == rows_marker[k]] = rows_marker[k + 1]
    # markers keep route prev (the shift is only on real rows); undo it for marker rows
    nxt[rows_marker] = anchors[rows_marker]
    return nxt


@pytest.mark.parametrize("move_last", [True, False], ids=["move_last", "interleaved"])
def test_ours_causal(model_parallel, move_last):
    b, s, n = 2, 128, 16
    g = torch.Generator().manual_seed(7)
    t = torch.randint(0, 999, (b, s), generator=g)
    pos = torch.arange(s).expand(b, -1)
    nt, _, _, npos, is_marker = insert_regular_chunk_markers(t, t, torch.ones(b, s), pos, n, 999,
                                                             move_last=move_last)
    model = _tiny_moe_gpt(nt.shape[1])
    layout, anchors = _anchors(b, s, n, move_last)
    assert torch.equal(layout.is_marker.cpu(), is_marker)
    rows_real = (~is_marker[0]).nonzero()[:, 0]  # storage row of real token j

    def run(tokens, anchors_):
        ma.set_marker_layout(layout)
        cr.set_external_chunk_anchors(anchors_)
        with torch.no_grad():
            out = model(tokens.cuda(), npos[:1].cuda(), None)  # [b, L, V]
        return out[:, rows_real.cuda()]  # real-token logits in position order [b, s, V]

    def perturb_after(tokens, t_pos):
        out = tokens.clone()
        cols = rows_real[t_pos + 1:]
        noise = torch.randint(0, 900, out[:, cols].shape, generator=g)
        out[:, cols] = (out[:, cols] + 1 + noise) % 999
        return out

    leaks = {}
    shifted = _shift_to_next_marker(anchors, layout)
    for name, anc in (("route_prev", anchors), ("next_marker", shifted)):
        base = run(nt, anc)
        worst_before, moved_after = 0.0, float("inf")
        for t_pos in (n - 1, 2 * n - 1, 2 * n + 5, 3 * n + 1, 5 * n + 10):  # boundaries + mid-chunk
            pert = run(perturb_after(nt, t_pos), anc)
            before = (pert[:, : t_pos + 1] - base[:, : t_pos + 1]).abs().max().item()
            after = (pert[:, t_pos + 1:] - base[:, t_pos + 1:]).abs().max().item()
            print(f"{name} {'move_last' if move_last else 'interleaved'} t={t_pos}: logits <= t "
                  f"max abs {before:.2e}, > t {after:.2e}")
            worst_before = max(worst_before, before)
            moved_after = min(moved_after, after)
        leaks[name] = worst_before
        assert moved_after > 1e-2  # the perturbation is real
    # route prev: exact up to fp32 kernel noise (expert GEMMs see other token counts)
    assert leaks["route_prev"] <= 1e-5, leaks
    # negative control: routing by the next marker leaks the rest of the chunk
    assert leaks["next_marker"] > 1e-3, leaks


def test_ours_markers_change_routing(model_parallel):
    """Non-vacuity: with marker routing on, the real-token logits differ from routing every real
    row by the first marker (one fixed expert set): the anchors are actually used."""
    b, s, n = 2, 128, 16
    g = torch.Generator().manual_seed(8)
    t = torch.randint(0, 999, (b, s), generator=g)
    pos = torch.arange(s).expand(b, -1)
    nt, _, _, npos, is_marker = insert_regular_chunk_markers(t, t, torch.ones(b, s), pos, n, 999,
                                                             move_last=True)
    model = _tiny_moe_gpt(nt.shape[1])
    layout, anchors = _anchors(b, s, n, True)
    fixed = anchors.clone()
    fixed[:s] = s  # every real token routed by marker 0
    outs = []
    for anc in (anchors, fixed):
        ma.set_marker_layout(layout)
        cr.set_external_chunk_anchors(anc)
        with torch.no_grad():
            outs.append(model(nt.cuda(), npos[:1].cuda(), None)[:, :s])
    # chunk 0 is routed by marker 0 either way; later chunks differ
    torch.testing.assert_close(outs[0][:, :n], outs[1][:, :n], rtol=0, atol=1e-5)
    assert (outs[0][:, n:] - outs[1][:, n:]).abs().max().item() > 1e-2
