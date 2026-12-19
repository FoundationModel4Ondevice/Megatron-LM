# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Hidden <chunk> markers in attention (megatron/core/transformer/marker_attention.py).

Reference: Galvatron-LM's ``marker_split_attention.py`` / ``variable_hidden_bias`` /
``hidden_marker_bias`` (commit a44ac0367), copied verbatim into ``chunk_marker_reference/``.
The CPU tests run fp32; the GPU tests run TE (flash, bf16, GQA 16/2, d 128) and a tiny GPTModel
with XSA and RoPE from position ids.
"""

import pytest
import torch
import torch.nn.functional as F

from megatron.core.transformer import marker_attention as ma
from megatron.training.chunk_markers import insert_regular_chunk_markers
from tests.unit_tests.chunk_marker_reference import galvatron_hidden_bias_ref as gbias
from tests.unit_tests.chunk_marker_reference import galvatron_marker_split_attention_ref as gsplit

needs_gpu = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")


def _interleaved(b, s, n, device="cpu"):
    return ma.regular_marker_layout(b, n, s, device, move_last=False).is_marker


def _qkv(length, b, heads, groups, d, seed=0, dtype=torch.float32, device="cpu"):
    g = torch.Generator(device="cpu").manual_seed(seed)
    mk = lambda h: torch.randn(length, b, h, d, generator=g).to(device=device, dtype=dtype)
    return mk(heads), mk(groups), mk(groups)


def _bias_attention(q, k, v, bias, scale):
    """Reference: SDPA (math) with the additive bias, sbhd GQA -> [L, b, heads * d]."""
    length, b, heads, d = q.shape
    rep = heads // k.shape[2]
    qq = q.permute(1, 2, 0, 3).float()
    kk = k.permute(1, 2, 0, 3).float().repeat_interleave(rep, dim=1)
    vv = v.permute(1, 2, 0, 3).float().repeat_interleave(rep, dim=1)
    o = F.scaled_dot_product_attention(qq, kk, vv, attn_mask=bias.float(), scale=scale)
    return o.permute(2, 0, 1, 3).reshape(length, b, heads * d)


def _to_last(x, is_marker):
    """Interleaved storage [L, b, ...] -> markers stored last (stable: reals, then markers)."""
    perm = torch.sort(is_marker.to(torch.uint8), dim=1, stable=True).indices.t()  # [L, b]
    return ma._permute_tokens(x, perm.to(x.device))


@pytest.mark.parametrize("n,s", [(16, 128), (4, 32), (1, 8)])
def test_hide_bias_matches_galvatron(n, s):
    is_marker = _interleaved(3, s, n)
    length = is_marker.shape[1]
    ours = ma.marker_hide_bias(is_marker, torch.float32, causal=False)
    assert torch.equal(ours, gbias.variable_hidden_bias(is_marker, torch.float32))
    assert torch.equal(ours, gbias.hidden_marker_bias(3, length, n, "cpu", torch.float32))
    # With the causal part: a marker sees the real tokens before it and itself, nothing else; a
    # real token the real tokens up to itself.
    allowed = ma.marker_hide_bias(is_marker)[0, 0] == 0
    pos = torch.arange(length)
    m = is_marker[0]
    expect = (pos[None, :] <= pos[:, None]) & ~m[None, :]
    expect |= torch.eye(length, dtype=torch.bool)
    assert torch.equal(allowed, expect)


@pytest.mark.parametrize("move_last", [False, True])
@pytest.mark.parametrize("n,s,heads,groups", [(16, 128, 4, 2), (4, 32, 4, 4), (8, 64, 8, 1)])
def test_split_equals_bias(move_last, n, s, heads, groups):
    """Split attention (both storage layouts) = SDPA with marker_hide_bias (fp32: 1e-5)."""
    b, d = 2, 16
    is_marker = _interleaved(b, s, n)
    q, k, v = _qkv(is_marker.shape[1], b, heads, groups, d)
    ref = _bias_attention(q, k, v, ma.marker_hide_bias(is_marker), d ** -0.5)
    if move_last:
        layout = ma.regular_marker_layout(b, n, s, "cpu", move_last=True)
        out = ma.marker_split_attention(*(_to_last(x, is_marker) for x in (q, k, v)), layout)
        ref = _to_last(ref, is_marker)
    else:
        out = ma.marker_split_attention(q, k, v, is_marker)  # is_marker tensor -> layout built
    torch.testing.assert_close(out, ref, rtol=1e-5, atol=1e-5)


def test_split_equals_bias_per_sample_layout_and_grads():
    """Markers at other places in each sample (per-sample permutation path) and the backward
    (the permutation's backward is the inverse permutation): split = bias in fp32."""
    b, length, m, heads, groups, d = 3, 40, 5, 4, 2, 8
    g = torch.Generator().manual_seed(7)
    is_marker = torch.zeros(b, length, dtype=torch.bool)
    for i in range(b):
        is_marker[i, torch.randperm(length, generator=g)[:m]] = True
    layout = ma.build_marker_layout(is_marker)
    assert layout.perm.shape == (length, b)  # per-sample path
    q, k, v = (x.requires_grad_() for x in _qkv(length, b, heads, groups, d, seed=8))
    go = torch.randn(length, b, heads * d, generator=g)
    out = ma.marker_split_attention(q, k, v, layout)
    grads = torch.autograd.grad(out, (q, k, v), go)
    ref = _bias_attention(q, k, v, ma.marker_hide_bias(is_marker), d ** -0.5)
    ref_grads = torch.autograd.grad(ref, (q, k, v), go)
    torch.testing.assert_close(out, ref, rtol=1e-5, atol=1e-5)
    for a, r in zip(grads, ref_grads):
        torch.testing.assert_close(a, r, rtol=1e-5, atol=1e-5)
    # the regular layout takes the shared [L] permutation
    assert ma.regular_marker_layout(2, 4, 16, "cpu", move_last=False).perm.shape == (20,)


@pytest.mark.parametrize("move_last", [False, True])
def test_matches_galvatron_split(move_last):
    """Same tensors as Galvatron's set_marker_split + marker_split_attention (bit-exact on CPU)."""
    b, s, n, heads, groups, d = 2, 128, 16, 4, 2, 16
    layout = ma.regular_marker_layout(b, n, s, "cpu", move_last=move_last)
    q, k, v = _qkv(s + s // n, b, heads, groups, d, seed=1)
    real = ma.sdpa_causal_attention(d ** -0.5)
    ours = ma.marker_split_attention(q, k, v, layout, real_attention=real)
    gsplit.set_marker_split(layout.is_marker, s, visible=layout.before if move_last else None)
    try:
        assert torch.equal(gsplit._STATE["mask"], layout.mask)
        assert torch.equal(gsplit._STATE["before"], layout.before)
        theirs = gsplit.marker_split_attention(real, q, k, v, d ** -0.5)
    finally:
        gsplit.set_marker_split(None, s)
    assert torch.equal(ours, theirs)


@pytest.mark.parametrize("move_last", [False, True])
def test_real_tokens_ignore_markers(move_last):
    """Changing the markers' q/k/v (their hidden states) leaves every real output unchanged."""
    b, s, n, heads, groups, d = 2, 64, 16, 4, 2, 16
    layout = ma.regular_marker_layout(b, n, s, "cpu", move_last=move_last)
    m = layout.is_marker
    q, k, v = _qkv(s + s // n, b, heads, groups, d, seed=2)
    out = ma.marker_split_attention(q, k, v, layout)
    q2, k2, v2 = (x.clone() for x in (q, k, v))
    for x in (q2, k2, v2):
        x[m.t()] = torch.randn_like(x[m.t()]) * 10
    out2 = ma.marker_split_attention(q2, k2, v2, layout)
    assert torch.equal(out[~m.t()], out2[~m.t()])
    assert not torch.allclose(out[m.t()], out2[m.t()])
    if not move_last:  # the bias path too
        bias = ma.marker_hide_bias(m)
        r1, r2 = (_bias_attention(*x, bias, d ** -0.5) for x in ((q, k, v), (q2, k2, v2)))
        torch.testing.assert_close(r1[~m.t()], r2[~m.t()], rtol=0, atol=0)


@pytest.mark.parametrize("move_last", [False, True])
def test_marker_sees_only_real_before_and_itself(move_last):
    """Marker c's output depends only on the real tokens before it (chunks < c) and itself: changing
    the real tokens of its own chunk and later, or any other marker, leaves it unchanged; changing
    an earlier real token or the marker itself changes it."""
    b, s, n, heads, groups, d = 1, 64, 16, 4, 2, 16
    layout = ma.regular_marker_layout(b, n, s, "cpu", move_last=move_last)
    m = layout.is_marker[0]
    rows_marker = m.nonzero()[:, 0]  # storage row of marker c
    rows_real = (~m).nonzero()[:, 0]  # storage row of real token j
    q, k, v = _qkv(s + s // n, b, heads, groups, d, seed=3)
    out = ma.marker_split_attention(q, k, v, layout)
    c = 2  # sees real tokens 0 .. 2n-1
    row = rows_marker[c]

    def perturbed(rows):
        q2, k2, v2 = (x.clone() for x in (q, k, v))
        for x in (k2, v2):
            x[rows] += 3.0
        q2[rows[rows != row]] += 3.0
        return ma.marker_split_attention(q2, k2, v2, layout)[row]

    later_real = rows_real[c * n:]
    other_markers = rows_marker[torch.arange(len(rows_marker)) != c]
    assert torch.equal(perturbed(later_real), out[row])
    assert torch.equal(perturbed(other_markers), out[row])
    assert not torch.allclose(perturbed(rows_real[c * n - 1 : c * n]), out[row])
    assert not torch.allclose(perturbed(row.view(1)), out[row])
    # Marker 0 sees only itself: its attention output is its own value.
    torch.testing.assert_close(
        out[rows_marker[0], 0].view(heads, d),
        v[rows_marker[0], 0].repeat_interleave(heads // groups, dim=0),
    )


def test_layout_cache_and_context():
    a = ma.regular_marker_layout(2, 16, 64, "cpu", move_last=False)
    assert ma.regular_marker_layout(2, 16, 64, "cpu", move_last=False) is a
    assert ma.regular_marker_layout(2, 16, 64, "cpu", move_last=True) is not a
    assert torch.equal(a.before[0], torch.arange(4) * 16)
    ma.set_marker_layout(a)
    try:
        assert ma.get_marker_layout() is a and ma.marker_split_active()
        ma.set_marker_layout(ma.regular_marker_layout(2, 16, 64, "cpu", move_last=False, split=False))
        assert not ma.marker_split_active() and ma.get_marker_layout().is_marker.shape == (2, 68)
    finally:
        ma.set_marker_layout(None)
    assert ma.get_marker_layout() is None


def test_layout_matches_insertion():
    """The cached layout is the one C1's insertion produces (is_marker; move-last 'before' = the
    markers' RoPE positions)."""
    b, s, n = 2, 64, 16
    t = torch.randint(0, 100, (b, s))
    pos = torch.arange(s).expand(b, -1)
    for move_last in (False, True):
        *_, npos, is_marker = insert_regular_chunk_markers(
            t, t, torch.ones(b, s), pos, n, 999, move_last=move_last
        )
        layout = ma.regular_marker_layout(b, n, s, "cpu", move_last=move_last)
        assert torch.equal(layout.is_marker, is_marker)
        assert torch.equal(layout.before, npos[is_marker].view(b, -1))


# ------------------------------------------------------------------------------------------------
# GPU: TE attention (flash, bf16, GQA 16/2, d 128) and a tiny GPTModel end to end.
# ------------------------------------------------------------------------------------------------


@pytest.fixture
def model_parallel():
    from tests.unit_tests.test_utilities import Utils

    Utils.initialize_model_parallel(1, 1)
    yield
    ma.set_marker_layout(None)
    Utils.destroy_model_parallel()


@needs_gpu
def test_te_split_equals_bias_bf16(model_parallel):
    """TEDotProductAttention: split (flash + cuDNN SDPA) vs the cuDNN post_scale_bias path vs an
    fp32 reference, forward and backward, both layouts."""
    from megatron.core.extensions.transformer_engine import TEDotProductAttention
    from megatron.core.transformer.enums import AttnMaskType
    from megatron.core.transformer.transformer_config import TransformerConfig

    b, s, n, heads, groups, d = 2, 2048, 16, 16, 2, 128
    cfg = TransformerConfig(
        num_layers=1, hidden_size=heads * d, num_attention_heads=heads, num_query_groups=groups,
        kv_channels=d, attention_dropout=0.0, bf16=True, params_dtype=torch.bfloat16,
    )
    attn = TEDotProductAttention(cfg, 1, AttnMaskType.causal, "self").cuda()
    il = ma.regular_marker_layout(b, n, s, "cuda", move_last=False)
    ml = ma.regular_marker_layout(b, n, s, "cuda", move_last=True)
    m = il.is_marker
    q, k, v = _qkv(s + s // n, b, heads, groups, d, seed=4, dtype=torch.bfloat16, device="cuda")
    go = torch.randn(s + s // n, b, heads * d, device="cuda", dtype=torch.bfloat16)

    def run(layout, inputs, bias=None):
        ins = [x.detach().clone().requires_grad_() for x in inputs]
        ma.set_marker_layout(layout)
        out = attn(*ins, None, AttnMaskType.causal, attention_bias=bias)
        out.backward(go if layout is None or not layout.move_last else _to_last(go, m.cpu()))
        return out.detach(), [x.grad for x in ins]

    bias_out, bias_grads = run(None, (q, k, v), ma.marker_hide_bias(m, torch.bfloat16))
    split_out, split_grads = run(il, (q, k, v))
    last_out, last_grads = run(ml, [_to_last(x, m.cpu()) for x in (q, k, v)])
    # fp32 reference (math SDPA with the bias)
    ins32 = [x.detach().float().requires_grad_() for x in (q, k, v)]
    ref = _bias_attention(*ins32, ma.marker_hide_bias(m), d ** -0.5)
    ref.backward(go.float())
    # bf16: the bias kernel itself is ~1 ulp off the fp32 reference at |out| ~ 1 (max abs ~9e-3), so
    # the split path is held to the bias kernel's own accuracy (bounds below).
    def stats(x, y):
        diff = (x.float() - y.float()).abs()
        return diff.max().item(), diff.mean().item()

    rows = {"out": (split_out, bias_out, ref.detach(), last_out)}
    for i, name in enumerate(("dq", "dk", "dv")):
        rows[name] = (split_grads[i], bias_grads[i], ins32[i].grad, last_grads[i])
    for name, (sp, bi, rf, la) in rows.items():
        sp_max, sp_mean = stats(sp, rf)
        bi_max, bi_mean = stats(bi, rf)
        sb_max, sb_mean = stats(sp, bi)
        print(f"{name}: split vs fp32 max {sp_max:.2e} mean {sp_mean:.2e} | bias vs fp32 max "
              f"{bi_max:.2e} mean {bi_mean:.2e} | split vs bias max {sb_max:.2e} mean {sb_mean:.2e}")
        # Max errors of two nondeterministic bf16 kernels are noisy: fixed bounds on the max, ratio
        # bounds on the mean. out: split vs bias within 1 bf16 ulp at |out| ~ 1 (2^-7 = 7.8e-3).
        # Gradients: dk/dv of a real key add two bf16 partial sums (flash + SDPA parts), one
        # rounding more than the bias kernel; bounded at 2x the bias kernel's measured max (~5e-2).
        if name == "out":
            assert sb_max <= 2 ** -7, name
        else:
            assert sp_max <= 0.1, name
        assert sp_mean <= 1.25 * bi_mean + 1e-5, name
        assert sb_mean < 1e-3, name
        # move-last = interleaved split up to the row permutation (same kernels on the same rows;
        # the flash backward accumulates in a different order, so gradients match to rounding)
        if name == "out":
            torch.testing.assert_close(la, _to_last(sp, m.cpu()), rtol=0, atol=0)
        else:
            la_max, la_mean = stats(la, _to_last(sp, m.cpu()))
            print(f"{name}: move-last vs interleaved max {la_max:.2e} mean {la_mean:.2e}")
            assert la_max <= bi_max and la_mean < 1e-4, name


def _tiny_gpt(length, xsa=True, dtype=torch.float32):
    from megatron.core.models.gpt import GPTModel
    from megatron.core.models.gpt.gpt_layer_specs import get_gpt_layer_with_transformer_engine_spec
    from megatron.core.tensor_parallel.random import model_parallel_cuda_manual_seed
    from megatron.core.transformer.transformer_config import TransformerConfig

    model_parallel_cuda_manual_seed(123)
    cfg = TransformerConfig(
        num_layers=2, hidden_size=256, num_attention_heads=4, num_query_groups=2, kv_channels=64,
        use_cpu_initialization=True, bf16=dtype == torch.bfloat16, params_dtype=dtype,
        hidden_dropout=0.0, attention_dropout=0.0, qk_layernorm=True,
        exclusive_self_attention=xsa,
    )
    model = GPTModel(
        config=cfg, transformer_layer_spec=get_gpt_layer_with_transformer_engine_spec(qk_layernorm=True),
        vocab_size=1024, max_sequence_length=length, position_embedding_type="rope",
    ).cuda().eval()
    return model, cfg


@needs_gpu
@pytest.mark.parametrize("mode", ["bias", "split", "split_last"])
def test_gpt_model_hidden_markers(model_parallel, mode):
    """GPTModel with XSA + qk-norm + GQA + RoPE from position ids: with hidden markers, the real-row
    logits equal the marker-free model's (same weights), and a marker's logits depend only on the
    real tokens before it."""
    b, s, n = 2, 128, 16
    move_last = mode == "split_last"
    g = torch.Generator().manual_seed(5)
    t = torch.randint(0, 999, (b, s), generator=g)
    pos = torch.arange(s).expand(b, -1)
    nt, _, _, npos, is_marker = insert_regular_chunk_markers(
        t, t, torch.ones(b, s), pos, n, 999, move_last=move_last
    )
    model, cfg = _tiny_gpt(nt.shape[1])
    layout = ma.regular_marker_layout(b, n, s, "cuda", move_last=move_last, split=mode != "bias")

    def marker_run(tokens):
        cfg.rope_from_position_ids = True
        ma.set_marker_layout(layout)
        kw = {}
        if mode == "bias":
            kw = {"extra_block_kwargs": {"attention_bias": ma.marker_hide_bias(layout.is_marker)}}
        with torch.no_grad():
            return model(tokens.cuda(), npos[:1].cuda(), None, **kw)

    out = marker_run(nt)  # [b, L, V]
    cfg.rope_from_position_ids = False
    ma.set_marker_layout(None)
    with torch.no_grad():
        plain = model(t.cuda(), torch.arange(s, device="cuda")[None], None)
    real = out[~is_marker.cuda()].view(b, s, -1)
    print(f"{mode}: real logits vs marker-free max abs {(real - plain).abs().max().item():.2e}, "
          f"max |logit| {plain.abs().max().item():.2e}")
    # split: the real rows run the very kernel of the marker-free model (bit-exact); bias: TE's
    # biased fp32 attention is another kernel (TF32 matmuls), hence 2e-3. Visible markers move
    # the real logits by far more (checked below).
    atol = 2e-3 if mode == "bias" else 1e-5
    torch.testing.assert_close(real, plain, rtol=0, atol=atol)
    # Marker c = 2 sees real tokens 0 .. 2n-1 only: change real tokens from 2n on and other markers.
    rows_marker = is_marker[0].nonzero()[:, 0]
    rows_real = (~is_marker[0]).nonzero()[:, 0]
    c = 2
    nt2 = nt.clone()
    nt2[:, rows_real[c * n:]] = (nt2[:, rows_real[c * n:]] + 7) % 999
    out2 = marker_run(nt2)
    # split: exact up to 1e-5. bias: TE's fp32 biased attention (TF32 GEMMs) is not row-invariant
    # to other rows' inputs (up to 3e-4 seen), hence the same 2e-3 as above.
    torch.testing.assert_close(out2[:, rows_marker[c]], out[:, rows_marker[c]], rtol=0, atol=atol)
    nt3 = nt.clone()
    nt3[:, rows_real[c * n - 1]] = (nt3[:, rows_real[c * n - 1]] + 7) % 999
    moved = (marker_run(nt3)[:, rows_marker[c]] - out[:, rows_marker[c]]).abs().max().item()
    print(f"{mode}: marker logits move {moved:.2e} when an earlier real token changes")
    assert moved > 1e-2
    # Visible markers (no hide) do change the real rows: the test is not vacuous.
    if mode == "split":
        cfg.rope_from_position_ids = True
        ma.set_marker_layout(None)
        with torch.no_grad():
            vis = model(nt.cuda(), npos[:1].cuda(), None)
        leak = (vis[~is_marker.cuda()].view(b, s, -1) - plain).abs().max().item()
        print(f"visible markers: real logits vs marker-free max abs {leak:.2e}")
        assert leak > 1e-1


@needs_gpu
def test_gpt_model_marker_rows_same_across_modes(model_parallel):
    """One GPTModel (XSA, qk-norm, GQA, RoPE from position ids): the full logits, marker rows
    included (what the marker routing reads), agree between the bias, interleaved-split and
    move-last-split paths."""
    b, s, n = 2, 128, 16
    g = torch.Generator().manual_seed(6)
    t = torch.randint(0, 999, (b, s), generator=g)
    pos = torch.arange(s).expand(b, -1)
    ins = {ml: insert_regular_chunk_markers(t, t, torch.ones(b, s), pos, n, 999, move_last=ml)
           for ml in (False, True)}
    model, cfg = _tiny_gpt(ins[False][0].shape[1])
    cfg.rope_from_position_ids = True
    outs = {}
    with torch.no_grad():
        for mode in ("bias", "split", "split_last"):
            ml = mode == "split_last"
            nt, _, _, npos, _ = ins[ml]
            layout = ma.regular_marker_layout(b, n, s, "cuda", move_last=ml, split=mode != "bias")
            ma.set_marker_layout(layout)
            kw = {}
            if mode == "bias":
                kw = {"extra_block_kwargs": {"attention_bias": ma.marker_hide_bias(layout.is_marker)}}
            outs[mode] = model(nt.cuda(), npos[:1].cuda(), None, **kw)  # [b, L, V]
    il_marker = ins[False][4].cuda()
    # move-last rows -> interleaved order: reals in order, markers in order
    last = torch.empty_like(outs["split_last"])
    last[~il_marker] = outs["split_last"][:, :s].reshape(-1, last.shape[-1])
    last[il_marker] = outs["split_last"][:, s:].reshape(-1, last.shape[-1])
    print(f"marker rows: split vs bias max abs "
          f"{(outs['split'] - outs['bias'])[il_marker].abs().max().item():.2e}, "
          f"split vs move-last {(outs['split'] - last).abs().max().item():.2e}")
    torch.testing.assert_close(outs["split"], outs["bias"], rtol=0, atol=2e-3)  # bias: TF32 path
    torch.testing.assert_close(last, outs["split"], rtol=0, atol=1e-5)
