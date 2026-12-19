# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""<chunk> marker insertion (megatron/training/chunk_markers.py, ported from Galvatron-LM).

CPU only. The reference is Galvatron's hidden-marker path that route_prev_01 ran
(``apply_variable_chunk_markers`` with the regular placement -> ``regular_positions`` +
``insert_variable_chunk_markers`` / ``..._last``), copied verbatim into
``chunk_marker_reference/galvatron_chunk_markers_ref.py``.
"""

import sys

import pytest
import torch

from megatron.training.chunk_markers import (
    insert_regular_chunk_markers,
    marked_seq_length,
    strip_chunk_markers,
)
from tests.unit_tests.chunk_marker_reference import galvatron_chunk_markers_ref as ref

MARKER = 128002  # <|reserved_special_token_0|> of the Llama-3.2 tokenizer
EOD = 128001  # <|end_of_text|>
VOCAB = 128256


def _batch(b=3, s=64, seed=0, eod_mask=True):
    """A GPT-dataset style batch: labels = next token, loss mask 0 on EOD targets."""
    g = torch.Generator().manual_seed(seed)
    window = torch.randint(0, 128000, (b, s + 1), generator=g)
    window[torch.rand(b, s + 1, generator=g) < 0.1] = EOD  # documents end inside the row
    tokens, labels = window[:, :-1].clone(), window[:, 1:].clone()
    loss_mask = torch.ones(b, s, dtype=torch.float)
    if eod_mask:
        loss_mask[labels == EOD] = 0.0  # --eod-mask-loss
    position_ids = torch.arange(s).unsqueeze(0).expand(b, -1).clone()
    return tokens, labels, loss_mask, position_ids


def _insert(n=16, move_last=False, **kw):
    t, l, m, p = _batch(**kw)
    return (t, l, m, p), insert_regular_chunk_markers(t, l, m, p, n, MARKER, move_last=move_last)


@pytest.mark.parametrize("move_last", [False, True])
def test_real_targets_unchanged(move_last):
    (t, l, m, p), (nt, nl, nm, npos, is_marker) = _insert(move_last=move_last)
    b, s = t.shape
    assert nt.shape == (b, s + s // 16) == is_marker.shape
    assert int(is_marker.sum(1).unique()) == s // 16
    # Without the marker rows, every (token, label, loss mask, position) is the original, in order.
    for new, old in ((nt, t), (nl, l), (nm, m), (npos, p)):
        assert torch.equal(strip_chunk_markers(new, is_marker), old)
    # Markers never carry loss: marker rows and any row whose label is the marker have mask 0.
    assert (nt[is_marker] == MARKER).all()
    assert (nm[is_marker] == 0).all()
    assert (nm[nl == MARKER] == 0).all()
    assert not (nl[~is_marker] == MARKER).any()  # no real token is trained to emit <chunk>
    if not move_last:
        # Galvatron layout: the marker of chunk c sits in front of it, at c * (N + 1).
        assert torch.equal(is_marker[0].nonzero().flatten(), torch.arange(0, s + s // 16, 17))
    else:
        assert is_marker[:, s:].all() and not is_marker[:, :s].any()


def test_roundtrip_strip_markers():
    (t, _, _, _), (nt, _, _, _, is_marker) = _insert()
    assert torch.equal(strip_chunk_markers(nt, is_marker), t)
    # The marker id can also occur as a real token: stripping goes by is_marker, not by id.
    t2 = t.clone()
    t2[0, 5] = MARKER
    l2, m2, p2 = _batch()[1:]
    nt2, _, _, _, im2 = insert_regular_chunk_markers(t2, l2, m2, p2, 16, MARKER)
    assert torch.equal(strip_chunk_markers(nt2, im2), t2)


def test_loss_mask_and_loss_match_no_marker_run():
    """--eod-mask-loss still applies; language_model_loss gives the same (sum, count)."""
    from megatron.training.losses import language_model_loss

    (t, l, m, p), (nt, nl, nm, npos, is_marker) = _insert(eod_mask=True)
    assert (m == 0).any()  # the batch does have EOD-masked targets
    assert torch.equal(nm.sum(1), m.sum(1))  # per row
    # Per-token losses: the real rows carry the losses of the no-marker run, marker rows garbage.
    g = torch.Generator().manual_seed(1)
    base = torch.rand(t.shape, generator=g) * 5
    marked = torch.full(nt.shape, 1e4)
    marked[~is_marker] = base.flatten()
    loss0, n0, _ = language_model_loss(m, base)
    loss1, n1, _ = language_model_loss(nm, marked)
    assert int(n0) == int(n1) == int(m.sum())
    torch.testing.assert_close(loss1, loss0, rtol=0, atol=0)


def test_rope_positions():
    """--rope-from-position-ids rule of Galvatron: real token j -> j, a marker -> the position of
    the real token right after it (c * N for chunk c)."""
    for move_last in (False, True):
        (t, _, _, _), (_, _, _, npos, is_marker) = _insert(move_last=move_last)
        s = t.shape[1]
        assert torch.equal(npos[is_marker].view(t.shape[0], -1)[0], torch.arange(0, s, 16))
        assert torch.equal(npos[~is_marker].view(t.shape[0], -1)[0], torch.arange(s))
        if not move_last:  # the marker and the real token after it share a position
            assert torch.equal(npos[:, ::17], npos[:, 1::17])


@pytest.mark.parametrize("move_last", [False, True])
@pytest.mark.parametrize("n,s", [(16, 64), (4, 32), (1, 8), (64, 128)])
def test_matches_galvatron_reference(move_last, n, s):
    """Same tokens / loss mask / RoPE positions / marker rows as Galvatron's hidden regular markers
    (labels compared on the real rows: Galvatron gives marker rows the EOD id as a dummy label)."""
    (t, l, m, p), (nt, nl, nm, npos, is_marker) = _insert(n=n, s=s, move_last=move_last)
    insert = ref.insert_variable_chunk_markers_last if move_last else ref.insert_variable_chunk_markers
    inserts = [ref.regular_positions(s, n, s // n) for _ in range(t.shape[0])]
    gt, gl, gm, gpos, _anchors, gmark = insert(
        t, l, m, inserts, marker_id=MARKER, pad_id=EOD, slots=s // n, route='prev'
    )
    assert torch.equal(nt, gt)
    assert torch.equal(nm, gm)
    assert torch.equal(npos, gpos)
    assert torch.equal(is_marker, gmark)
    assert torch.equal(nl[~is_marker], gl[~gmark])


def test_bad_interval():
    t, l, m, p = _batch(s=64)
    with pytest.raises(ValueError, match="must divide"):
        insert_regular_chunk_markers(t, l, m, p, 24, MARKER)
    assert marked_seq_length(8192, 16) == 8704


def test_rotary_pos_emb_from_position_ids():
    """A marker row gets the RoPE angles of the real token after it; one row keeps [s, 1, 1, d]."""
    from megatron.core.models.common.embeddings.rope_utils import rotary_pos_emb_from_position_ids

    (t, _, _, _), (nt, _, _, npos, is_marker) = _insert()
    length, d = nt.shape[1], 8
    inv = 1.0 / (10000 ** (torch.arange(0, d, 2).float() / d))
    freqs = torch.outer(torch.arange(length).float(), inv)
    table = torch.cat([freqs, freqs], -1)[:, None, None, :]  # [L, 1, 1, d], as RotaryEmbedding
    one = rotary_pos_emb_from_position_ids(table, npos[:1])
    assert one.shape == (length, 1, 1, d)
    assert torch.equal(one[1::17], one[0::17])  # marker == next real token
    real = one[~is_marker[0]]
    assert torch.equal(real, table[: t.shape[1]])  # real tokens keep marker-free angles
    many = rotary_pos_emb_from_position_ids(table, npos)
    assert many.shape == (length, nt.shape[0], 1, d)
    assert torch.equal(many[:, 1], one[:, 0])


def _marker_args(monkeypatch, **overrides):
    from megatron.training.arguments import parse_args

    monkeypatch.setattr(sys, "argv", ["t"])
    args = parse_args()
    for k, v in dict(
        num_layers=2, hidden_size=128, num_attention_heads=4, max_position_embeddings=1024,
        seq_length=1024, micro_batch_size=1, position_embedding_type='rope',
        create_attention_mask_in_dataloader=False, eod_mask_loss=True,
        chunk_marker_interval=16, chunk_marker_token_id=MARKER, rope_from_position_ids=True,
    ).items():
        setattr(args, k, v)
    for k, v in overrides.items():
        setattr(args, k, v)
    return args


def test_validate_args(monkeypatch):
    from megatron.training.arguments import validate_args

    monkeypatch.setenv("CUDA_DEVICE_MAX_CONNECTIONS", "1")  # TP/CP cases check it on GPU nodes
    args = validate_args(_marker_args(monkeypatch))
    assert args.seq_length == 1024  # the dataset / token accounting width stays real tokens
    for overrides, match in (
        (dict(chunk_marker_interval=24), "must divide"),
        (dict(chunk_marker_token_id=None), "chunk-marker-token-id"),
        (dict(rope_from_position_ids=False), "rope-from-position-ids"),
        (dict(tensor_model_parallel_size=2, world_size=2), "TP = CP = PP = 1"),
        (dict(context_parallel_size=2, world_size=2), "TP = CP = PP = 1"),
        (dict(pipeline_model_parallel_size=2, world_size=2), "TP = CP = PP = 1"),
        (dict(sft=True), "packed"),
        (dict(reset_position_ids=True), "plain rows"),
        (dict(create_attention_mask_in_dataloader=True), "plain rows"),
        (dict(chunk_marker_interval=0), "only used with --chunk-marker-interval"),
        (dict(chunk_marker_interval=0, rope_from_position_ids=False, chunk_marker_hide=True),
         "need --chunk-marker-interval"),
        (dict(chunk_marker_split_attention=True), "needs --chunk-marker-hide"),
        (dict(chunk_marker_hide=True, chunk_marker_move_last=True), "needs --chunk-marker-split"),
        (dict(chunk_marker_hide=True, transformer_impl='local'), "transformer_engine"),
    ):
        with pytest.raises(AssertionError, match=match):
            validate_args(_marker_args(monkeypatch, **overrides))
    for hide in (dict(chunk_marker_hide=True),
                 dict(chunk_marker_hide=True, chunk_marker_split_attention=True),
                 dict(chunk_marker_hide=True, chunk_marker_split_attention=True,
                      chunk_marker_move_last=True)):
        validate_args(_marker_args(monkeypatch, transformer_impl='transformer_engine',
                                   attention_dropout=0.0, **hide))


def test_cli_flags(monkeypatch):
    from megatron.training.argument_utils import core_transformer_config_from_args
    from megatron.training.arguments import parse_args

    monkeypatch.setattr(sys, "argv", [
        "t", "--chunk-marker-interval", "16", "--chunk-marker-token-id", str(MARKER),
        "--rope-from-position-ids", "--num-layers", "2", "--hidden-size", "128",
        "--num-attention-heads", "4", "--chunk-marker-hide", "--chunk-marker-split-attention",
        "--chunk-marker-move-last",
    ])
    args = parse_args()
    assert (args.chunk_marker_interval, args.chunk_marker_token_id) == (16, MARKER)
    assert args.chunk_marker_hide and args.chunk_marker_split_attention
    assert args.chunk_marker_move_last
    args.params_dtype = torch.float32
    assert core_transformer_config_from_args(args).rope_from_position_ids is True


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU (TE model)")
def test_gpt_model_rope_from_position_ids():
    """GPTModel wiring: with position_ids = 0..L-1 the flag changes nothing; with the marker
    positions it changes the output (both with fused and unfused RoPE)."""
    from megatron.core.models.gpt import GPTModel
    from megatron.core.models.gpt.gpt_layer_specs import get_gpt_layer_with_transformer_engine_spec
    from megatron.core.tensor_parallel.random import model_parallel_cuda_manual_seed
    from megatron.core.transformer.transformer_config import TransformerConfig
    from tests.unit_tests.test_utilities import Utils

    Utils.initialize_model_parallel(1, 1)
    try:
        b, s, n = 2, 64, 16
        t, l, m, p = _batch(b=b, s=s)
        t = t % 1000
        nt, _, _, npos, _ = insert_regular_chunk_markers(t, l, m, p, n, 999)
        length = nt.shape[1]
        nt = nt.cuda()
        model_parallel_cuda_manual_seed(123)
        cfg = TransformerConfig(
            num_layers=2, hidden_size=128, num_attention_heads=4, use_cpu_initialization=True,
            bf16=False, params_dtype=torch.float32, hidden_dropout=0.0, attention_dropout=0.0,
        )
        model = GPTModel(
            config=cfg, transformer_layer_spec=get_gpt_layer_with_transformer_engine_spec(),
            vocab_size=1024, max_sequence_length=length, position_embedding_type="rope",
        ).cuda().eval()
        ar = torch.arange(length, device="cuda")[None]
        outs = {}
        with torch.no_grad():
            for fusion in (True, False):
                for flag in (False, True):
                    # one model (same weights); the flags are read from its config at forward
                    cfg.apply_rope_fusion, cfg.rope_from_position_ids = fusion, flag
                    outs[fusion, flag, "arange"] = model(nt, ar, None)
                    if flag:
                        outs[fusion, flag, "marker"] = model(nt, npos[:1].cuda(), None)
                base = outs[fusion, False, "arange"]
                torch.testing.assert_close(outs[fusion, True, "arange"], base)
                assert (outs[fusion, True, "marker"] - base).abs().max() > 1e-3
        # fused vs unfused RoPE kernels, fp32 through 2 layers (unseeded CPU init): 1e-4 flaked
        # (2.2e-4 on 164 / 139k elements in a long C2 test session)
        torch.testing.assert_close(
            outs[True, True, "marker"], outs[False, True, "marker"], rtol=1e-3, atol=1e-3
        )
    finally:
        Utils.destroy_model_parallel()
