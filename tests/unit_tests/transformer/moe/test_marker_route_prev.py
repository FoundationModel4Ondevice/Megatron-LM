# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Marker routing, route prev (C3, "Ours"): ``chunk_router.marker_route_prev_anchors`` and the
external-anchor path of ``ChunkTopKRouter``. CPU only (the router / model tests are in
``test_ours_causal.py``).

Reference: Galvatron-LM route_prev_01 (``--chunk-marker-route prev --chunk-marker-first shared_only
--moe-chunk-external-anchors``): ``insert_variable_chunk_markers[_last](route='prev')`` anchors ->
``router_anchors(..., 'shared_only', first_row)`` (commit a44ac0367, copied verbatim into
``tests/unit_tests/chunk_marker_reference/``).
"""

import sys

import pytest
import torch

from megatron.core.transformer import marker_attention as ma
from megatron.core.transformer.moe.chunk_router import (
    gather_anchor_logits,
    marker_route_prev_anchors,
)
from megatron.training.chunk_markers import insert_regular_chunk_markers
from tests.unit_tests.chunk_marker_reference import galvatron_chunk_markers_ref as gref
from tests.unit_tests.chunk_marker_reference import galvatron_route_prev_ref as gprev

MARKER = 128002


def _ours(layout):
    return marker_route_prev_anchors(layout.is_marker, layout.before, layout.num_real, layout.perm)


def _galvatron(b, s, n, move_last, inserts=None):
    """Router anchors ``[L, b]`` of route_prev_01 (variable-marker path, regular placement)."""
    tokens = torch.randint(0, 1000, (b, s))
    inserts = inserts or [gref.regular_positions(s, n, s // n)] * b
    slots = max(len(i) for i in inserts)
    insert = (gref.insert_variable_chunk_markers_last if move_last
              else gref.insert_variable_chunk_markers)
    out = insert(tokens, tokens, torch.ones(b, s), inserts, marker_id=MARKER, pad_id=0, slots=slots,
                 route='prev')
    anchors, is_marker = out[4], out[5]
    ra = gprev.router_anchors(anchors.t().contiguous(), 'shared_only',
                              first_row=s if move_last else 0)
    return ra, is_marker


@pytest.mark.parametrize("move_last", [False, True], ids=["interleaved", "move_last"])
@pytest.mark.parametrize("b,s,n", [(2, 64, 16), (3, 8192, 16), (1, 48, 1), (2, 64, 64)])
def test_marker_route_prev(move_last, b, s, n):
    """Our anchors == Galvatron's (route prev, first marker shared-only) for both layouts, and the
    routed chunk boundaries (Galvatron ``external_chunk_boundaries``) are the same: M - 1 per
    sample."""
    layout = ma.regular_marker_layout(b, n, s, "cpu", move_last=move_last)
    ours = _ours(layout)
    ref, is_marker = _galvatron(b, s, n, move_last)
    assert torch.equal(layout.is_marker, is_marker)
    assert ours.dtype == torch.long and ours.shape == (s + s // n, b)
    assert torch.equal(ours, ref)
    stats_rows = s if move_last else None
    bound = gprev.external_chunk_boundaries(ours, stats_rows)
    assert torch.equal(bound, gprev.external_chunk_boundaries(ref, stats_rows))
    assert bound.sum(0).tolist() == [s // n - 1] * b
    # interleaved: also Galvatron's regular (non-split) helper
    if not move_last:
        reg = gprev.router_anchors(gprev.regular_marker_anchors(b, s + s // n, n, 'prev', 'cpu'),
                                   'shared_only')
        assert torch.equal(ours, reg)


@pytest.mark.parametrize("move_last", [False, True], ids=["interleaved", "move_last"])
def test_anchor_semantics_explicit(move_last):
    """Ruling 1, spelled out: real token of chunk k -> marker k; marker k -> marker k - 1;
    marker 0 -> -1. Storage rows from the C1 insertion (the rows the router sees)."""
    b, s, n = 2, 64, 16
    t = torch.randint(0, 1000, (b, s))
    pos = torch.arange(s).expand(b, -1)
    _, _, _, npos, is_marker = insert_regular_chunk_markers(t, t, torch.ones(b, s), pos, n, MARKER,
                                                            move_last=move_last)
    layout = ma.regular_marker_layout(b, n, s, "cpu", move_last=move_last)
    anchors = _ours(layout)  # [L, b]
    rows_marker = is_marker[0].nonzero()[:, 0].tolist()
    rows_real = (~is_marker[0]).nonzero()[:, 0].tolist()
    for j, r in enumerate(rows_real):
        assert anchors[r].tolist() == [rows_marker[j // n]] * b, (j, r)
        # that marker has the RoPE position of the chunk's first real token: it sees chunks < k only
        assert npos[0, rows_marker[j // n]] == (j // n) * n
    assert anchors[rows_marker[0]].tolist() == [-1] * b
    for k in range(1, len(rows_marker)):
        assert anchors[rows_marker[k]].tolist() == [rows_marker[k - 1]] * b


def test_per_sample_layout_matches_galvatron():
    """Variable marker positions per sample (the per-sample permutation path of the interleaved
    layout): still Galvatron's anchors."""
    b, s = 3, 96
    g = torch.Generator().manual_seed(0)
    inserts = []
    for _ in range(b):
        cut = sorted(torch.randperm(s - 1, generator=g)[:5].add(1).tolist())
        inserts.append([0] + cut)
    ref, is_marker = _galvatron(b, s, None, False, inserts=inserts)
    layout = ma.build_marker_layout(is_marker)
    assert layout.perm.dim() == 2  # per-sample gather path
    assert torch.equal(_ours(layout), ref)


def test_gather_anchor_logits_matches_galvatron_and_cuts_shared_only():
    b, s, n, e = 2, 64, 16, 8
    layout = ma.regular_marker_layout(b, n, s, "cpu", move_last=True)
    anchors = _ours(layout)
    logits = torch.randn(s + s // n, b, e, dtype=torch.float64, requires_grad=True)
    pooled, shared_only = gather_anchor_logits(logits, anchors)
    ref = gprev.gather_anchor_logits(logits, anchors.clamp(min=0))
    assert torch.equal(shared_only, anchors < 0)
    assert shared_only.sum().item() == b and shared_only[s].all()  # marker 0 of every sample
    assert torch.equal(pooled[~shared_only], ref[~shared_only])
    assert torch.equal(pooled[shared_only], torch.zeros_like(pooled[shared_only]))
    # the -1 rows would read row 0 (real token 0, which nobody anchors on): no gradient there
    pooled.sum().backward()
    assert torch.equal(logits.grad[0], torch.zeros_like(logits.grad[0]))
    # marker m's row gets the gradient of its n real tokens + marker m + 1 (route prev)
    assert logits.grad[s].eq(n + 1).all() and logits.grad[s + s // n - 1].eq(n).all()


# ------------------------------------------------------------------------------------------------
# CLI / config checks
# ------------------------------------------------------------------------------------------------


def _ours_args(monkeypatch, **overrides):
    from megatron.training.arguments import parse_args

    monkeypatch.setattr(sys, "argv", ["t"])
    args = parse_args()
    for k, v in dict(
        num_layers=2, hidden_size=128, num_attention_heads=4, max_position_embeddings=1024,
        seq_length=1024, micro_batch_size=1, position_embedding_type='rope',
        create_attention_mask_in_dataloader=False, eod_mask_loss=True,
        chunk_marker_interval=16, chunk_marker_token_id=MARKER, rope_from_position_ids=True,
        chunk_marker_hide=True, chunk_marker_split_attention=True, chunk_marker_move_last=True,
        transformer_impl='transformer_engine', attention_dropout=0.0,
        num_experts=8, moe_ffn_hidden_size=64, moe_router_topk=2,
        moe_token_dispatcher_type="alltoall", moe_shared_expert_intermediate_size=64, bf16=True,
        moe_chunk_size=16, moe_chunk_lead=-1, moe_chunk_pooling='last',
        moe_chunk_external_anchors=True, moe_grouped_gemm=False,  # grouped GEMM queries the GPU
    ).items():
        setattr(args, k, v)
    for k, v in overrides.items():
        setattr(args, k, v)
    return args


def test_validate_args_ours(monkeypatch):
    from megatron.core.transformer.enums import AttnBackend
    from megatron.training.arguments import validate_args

    monkeypatch.setenv("CUDA_DEVICE_MAX_CONNECTIONS", "1")
    validate_args(_ours_args(monkeypatch))
    for overrides, match in (
        (dict(moe_chunk_size=17), "must equal --chunk-marker-interval"),
        (dict(moe_chunk_pooling='mean'), "--moe-chunk-pooling last --moe-chunk-lead -1"),
        (dict(moe_chunk_lead=0), "--moe-chunk-pooling last --moe-chunk-lead -1"),
        (dict(moe_chunk_size=None), "needs --moe-chunk-size"),
        (dict(chunk_marker_interval=0, rope_from_position_ids=False, chunk_marker_hide=False,
              chunk_marker_split_attention=False, chunk_marker_move_last=False),
         "needs --chunk-marker-interval"),
        # markers + the fixed chunk grid (no external anchors): rejected
        (dict(moe_chunk_external_anchors=False), "needs --moe-chunk-external-anchors"),
        # C2 review M1: only TE core attention honours the marker layout
        (dict(attention_backend=AttnBackend.local, spec=['local']), "needs TE core attention"),
        (dict(spec=['some.module', 'spec_fn']), "needs TE core attention"),
        # C2 review M3
        (dict(fp8_dot_product_attention=True), "FP8 dot product attention"),
        (dict(apply_query_key_layer_scaling=True), "apply-query-key-layer-scaling"),
    ):
        with pytest.raises(AssertionError, match=match):
            validate_args(_ours_args(monkeypatch, **overrides))


def test_cli_flag_and_config(monkeypatch):
    from megatron.core.transformer.transformer_config import TransformerConfig
    from megatron.training.argument_utils import core_transformer_config_from_args
    from megatron.training.arguments import parse_args

    monkeypatch.setattr(sys, "argv", [
        "t", "--num-layers", "2", "--hidden-size", "128", "--num-attention-heads", "4",
        "--num-experts", "8", "--moe-chunk-size", "16", "--moe-chunk-lead", "-1",
        "--moe-chunk-pooling", "last", "--moe-chunk-external-anchors",
        "--moe-token-dispatcher-type", "alltoall",
    ])
    args = parse_args()
    assert args.moe_chunk_external_anchors is True
    args.params_dtype = torch.float32
    assert core_transformer_config_from_args(args).moe_chunk_external_anchors is True

    kw = dict(num_layers=1, hidden_size=16, num_attention_heads=4, num_moe_experts=8,
              moe_ffn_hidden_size=16, moe_router_topk=2, moe_chunk_external_anchors=True,
              moe_token_dispatcher_type="alltoall")
    TransformerConfig(moe_chunk_size=16, moe_chunk_lead=-1, moe_chunk_pooling='last', **kw)
    with pytest.raises(ValueError, match="moe_chunk_pooling='last' and moe_chunk_lead=-1"):
        TransformerConfig(moe_chunk_size=16, moe_chunk_lead=0, moe_chunk_pooling='last', **kw)
    with pytest.raises(ValueError, match="needs moe_chunk_size"):
        TransformerConfig(**kw)
