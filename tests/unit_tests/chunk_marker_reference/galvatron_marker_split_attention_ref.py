# Verbatim copy of Galvatron-LM megatron/core/transformer/marker_split_attention.py (commit a44ac0367),
# the reference of tests/unit_tests/transformer/test_marker_attention.py. Do not edit.
# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Hidden chunk markers without an attention bias.

A hidden marker is invisible to every other position: the attention bias is ``-inf`` where the key
is a marker and the query another position, on top of the causal mask. TE then has to run the cuDNN
``post_scale_bias`` kernel, which is slower than flash attention. The same attention splits in two:

* real positions (everything that is not a marker, in order) attend causally to real positions
  only: plain causal attention on a sequence without markers, which the TE flash kernels run;
* each marker (as a query) attends to the real positions before it and to itself: ``M`` queries
  (``M`` = number of markers, e.g. 128) against ``R + M`` keys, run with SDPA and a small mask.
  With ``--chunk-marker-window N`` a marker sees only the real positions after the marker ``N`` before it
  (``N = 1``: its own chunk).
  With bidirectional encode chunks (``--chunk-bidir-encode-prob``) the real tokens of an encode chunk also see the
  rest of their chunk: the real part then runs as FlexAttention with a block mask.

Sliding window attention (``--window-size W,0``, per layer: ``marker_split_attention(..., window=W)``, ``None`` = a
full attention layer). A real token of a decode chunk sees the real positions ``[q - W, q]`` (TE's window), a marker the
``W`` real positions before it and itself. Bidirectional encode chunks use the window of the chunk's first token for the
whole chunk: every real token of an encode chunk starting at ``s`` (and its ``</encode>``, which reads the chunk) sees the
real positions ``[s - W, chunk end]``. The masks are built once per micro-batch and window.

``M = L - R`` marker rows per sample (``R`` = real sequence length): the regular, sentence128 and random
placements fill them all. With the markers stored last, chunk-size annealing (``--chunk-marker-anneal-to``),
sentence128_docstart and sentence_staged_doc leave unused slots after the last marker: pads, not markers,
with RoPE position ``R``. A pad attends to itself only and nothing attends to it; its output is unused (loss 0,
padding mask). The permutation, the inverse and the marker mask are built once per micro-batch
(``set_marker_split``) and shared by every layer.

TE per-layer CUDA graphs of attention (``--cuda-graph-impl transformer_engine --cuda-graph-modules attn``)
capture this function too: the graph keeps reading the tensors it saw while capturing. ``set_marker_split(...,
static=True)`` therefore copies each micro-batch's layout into the same tensors instead of replacing them, and
refuses a layout of another shape after a capture. Evaluation runs eager (TE replays the graphs in training mode
only) and sets its layout with ``static=False``, so a validation micro-batch of another shape is fine.
"""
import warnings
from typing import Callable, Dict, Optional

import torch
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

_STATE: Dict[str, object] = {}
_FLEX: Dict[str, Callable] = {}  # compiled flex_attention (built on first use)
_STATE_CUDNN_FAILED = False   # set when the cuDNN SDPA kernel is not available for these inputs
# static=True: one tensor per (name, shape, dtype, device), kept for the whole run. Only training micro-batches
# use it; after a capture, a layout of another shape is refused (see _CAPTURED).
_STATIC: Dict[tuple, torch.Tensor] = {}
# Signature (num_real, [batch, L], markers stored last, device) of the layout a CUDA graph captured; None before any
# capture. The graph froze the permutation (or its absence) and the run-long tensors of that shape and device.
_CAPTURED: Optional[tuple] = None
# Whether a layout was ever set: a graph captured while none is set would freeze the plain causal attention.
_EVER_SET = False
# The last training (static) layout. An evaluation sets its own layout with static=False; when the capture follows it
# (an evaluation at the step before the capture), check_marker_split_capture puts this one back.
_TRAIN_STATE: Dict[str, object] = {}


def _disable_cudnn(error: Exception) -> None:
    global _STATE_CUDNN_FAILED
    _STATE_CUDNN_FAILED = True
    warnings.warn(
        f"marker_split_attention: cuDNN SDPA failed for the marker queries ({error}); falling back to "
        "PyTorch's default SDPA kernel (~3x slower) for the rest of the process"
    )


def _static(name: str, value: torch.Tensor) -> torch.Tensor:
    """``value`` in the run-long tensor for its name and shape (copied in place after the first call)."""
    key = (name, tuple(value.shape), value.dtype, value.device)
    buf = _STATIC.get(key)
    if buf is None:
        _STATIC[key] = buf = value
    else:
        buf.copy_(value)
    return buf



def _lower_bound(visible: torch.Tensor, window: Optional[int]) -> Optional[torch.Tensor]:
    """``[b, M]`` first real position each marker sees with ``window`` (``--chunk-marker-window``): the real tokens
    before marker ``m - window`` stay hidden from marker ``m``. ``None``: no lower bound."""
    if window is None:
        return None
    return F.pad(visible, (window, 0))[:, : visible.shape[1]]


def _real_visible(num_real: int, visible: torch.Tensor, window: Optional[int]) -> torch.Tensor:
    """``[b, M, R]``: real position ``r`` is visible to marker ``m`` (``lo_m <= r < visible_m``)."""
    pos = torch.arange(num_real, device=visible.device)[None, None, :]
    seen = pos < visible[:, :, None]
    lo = _lower_bound(visible, window)
    return seen if lo is None else seen & (pos >= lo[:, :, None])


def _with_copies(mask: torch.Tensor, num_real: int, copy_start: torch.Tensor, chunk: int) -> torch.Tensor:
    """The marker mask ``[b, M, R + M]`` with the MLM copy rows (``chunk_markers.append_mlm_copies``) appended as more
    hidden rows: ``[b, M + X, R + M + X]``, ``X = C * (chunk + 1)`` for ``copy_start [b, C]``. A copy's tokens see the
    real tokens before its chunk and the copy's tokens (both directions); its marker also sees itself; a pad slot
    (``copy_start`` -1) only itself. The markers see no copy and no copy sees a marker."""
    b, m, _ = mask.shape
    dev = mask.device
    copies = copy_start.shape[1]
    x = copies * (chunk + 1)
    start = copy_start.repeat_interleave(chunk + 1, dim=1)  # [b, X]
    valid = start >= 0
    real = (torch.arange(num_real, device=dev)[None, None, :] < start[:, :, None]) & valid[:, :, None]  # [b, X, R]
    cid = torch.arange(x, device=dev) // (chunk + 1)
    off = torch.arange(x, device=dev) % (chunk + 1)
    same = cid[:, None] == cid[None, :]
    key_ok = (off[None, :] < chunk) | ((off[:, None] == chunk) & (off[None, :] == chunk))  # tokens; a marker: itself
    eye = torch.eye(x, dtype=torch.bool, device=dev)
    side = torch.where(valid[:, :, None], (same & key_ok)[None], eye[None])  # [b, X, X]
    top = torch.cat([mask, torch.zeros(b, m, x, dtype=torch.bool, device=dev)], dim=2)
    bottom = torch.cat([real, torch.zeros(b, x, m, dtype=torch.bool, device=dev), side], dim=2)
    return torch.cat([top, bottom], dim=1)


def side_mask_mod(num_real: int, vis: torch.Tensor, grp: torch.Tensor, kind: torch.Tensor):
    """FlexAttention ``mask_mod`` of the hidden rows (markers, then MLM copies; ``side_block_mask``) as queries against
    ``[real | hidden]`` keys, the same pattern as the dense mask of ``set_marker_split`` / ``_with_copies``: a row sees the
    real keys before ``vis`` and itself; a copy token also sees the tokens of its copy, a copy marker those and itself.
    ``vis`` / ``grp`` (copy id, -1 for markers and pads) / ``kind`` (0 marker, 1 copy token, 2 copy marker, 3 pad slot)
    are ``[b, S]``."""
    s = vis.shape[1]

    def mask_mod(b, h, q, k):
        is_real = k < num_real
        kk = torch.clamp(k - num_real, 0, s - 1)
        real_ok = is_real & (k < vis[b, q])
        same = (~is_real) & (kk == q)
        gq = grp[b, q]
        copy_ok = (~is_real) & (gq >= 0) & (grp[b, kk] == gq) & ((kind[b, kk] == 1) | ((kind[b, q] == 2) & (kind[b, kk] == 2)))
        return real_ok | same | copy_ok

    return mask_mod


def side_block_mask(visible: torch.Tensor, num_real: int, copy_start: torch.Tensor, chunk: int):
    """Block mask ``[b, 1, S, R + S]`` of the hidden rows (``side_mask_mod``): ``S = M + C (chunk + 1)``; ``visible [b, M]``
    (pads 0) as ``set_marker_split``, ``copy_start [b, C]`` as ``_with_copies``."""
    from torch.nn.attention.flex_attention import create_block_mask

    b, m = visible.shape
    dev = visible.device
    copies = copy_start.shape[1]
    start = copy_start.repeat_interleave(chunk + 1, dim=1)  # [b, X]
    valid = start >= 0
    off = torch.arange(copies * (chunk + 1), device=dev) % (chunk + 1)
    cid = torch.arange(copies * (chunk + 1), device=dev) // (chunk + 1)
    kind_c = torch.where(valid, torch.where(off == chunk, 2, 1)[None], torch.full_like(start, 3))
    vis = torch.cat([visible, start.clamp(min=0)], dim=1).to(torch.int64)
    grp = torch.cat([torch.full((b, m), -1, device=dev, dtype=torch.int64),
                     torch.where(valid, cid[None].expand(b, -1), torch.full_like(start, -1)).to(torch.int64)], dim=1)
    kind = torch.cat([torch.zeros(b, m, device=dev, dtype=torch.int64), kind_c.to(torch.int64)], dim=1)
    s = vis.shape[1]
    build = create_block_mask
    if visible.is_cuda:
        if "bm" not in _FLEX:
            _FLEX["bm"] = torch.compile(create_block_mask)
        build = _FLEX["bm"]
    return build(side_mask_mod(num_real, vis, grp, kind), B=b, H=None, Q_LEN=s, KV_LEN=num_real + s, device=dev)


def set_marker_split(
    is_marker: Optional[torch.Tensor], num_real: int, visible: Optional[torch.Tensor] = None, *, window: Optional[int] = None,
    encode: Optional[torch.Tensor] = None, chunk: int = 0, copies: Optional[torch.Tensor] = None, side_flex: bool = False,
    unit: Optional[torch.Tensor] = None, chunk_ids: Optional[torch.Tensor] = None, static: bool = False,
) -> None:
    """Set (or clear with ``None``) the marker layout ``is_marker [batch, L]`` of one micro-batch.

    ``visible [batch, M]`` (real tokens before each marker) means the markers are stored last
    (``[real | markers]``, ``--chunk-marker-move-last``): no permutation is needed at all. Rows after the
    last marker may be pads (not markers, RoPE position ``num_real``, so ``visible == num_real``); a pad
    attends to itself only.

    ``window`` (``--chunk-marker-window``): marker ``m`` sees only the real tokens after marker ``m - window``
    (``window = 1``: its own chunk). ``None``: every real token before it.

    ``encode`` ``[batch, R // chunk]`` bool (``--chunk-bidir-encode-prob``): the real tokens of an encode chunk (real
    positions ``[chunk * c, chunk * (c + 1))``) also see the later tokens of their chunk (bidirectional inside the chunk,
    causal across chunks). The real attention then runs as FlexAttention with that block mask instead of
    ``real_attention``. Markers stored last only.

    ``copies`` ``[batch, C]`` (``--chunk-mlm-copies``): first real position of each MLM copy appended after the
    markers (``chunk_markers.append_mlm_copies``, -1 = pad slot); the copy rows join the marker queries (``_with_copies``).
    ``unit`` ``[batch, R // chunk]`` long (``--chunk-bidir-encode-unit span``, with ``encode``): the first chunk of every
    encode chunk's run (-1 for decode chunks); a run is one bidirectional unit (``span_mask_mod``) and, in a sliding window
    layer, its tokens see real positions within the window on both sides; the markers keep the plain left window.
    ``chunk_ids`` ``[batch, R]`` long (with ``encode``, placements other than regular): the chunk (marker rank) of each
    real token. The chunks then have their own lengths per sample (``encode [batch, M]``): an encode chunk is real positions
    ``[start_c, end_c]`` of its sample instead of ``[chunk * c, chunk * (c + 1))``; the masks are otherwise the same.
    ``side_flex`` (``--chunk-mlm-copy-flex``, with ``copies``): the marker and copy queries run as FlexAttention on a block
    mask (``side_block_mask``) instead of dense SDPA with an additive mask: the same attention, only the visible blocks.

    ``static`` (CUDA graphs): keep the layout in run-long tensors, see the module docstring. Copying in place
    needs the previous micro-batch's backward to be done with perm/inv (no pipelining, which chunk anchors require
    anyway). EP overlap (--overlap-moe-expert-parallel-comm) runs the next forward before that backward: only the
    markers-last layout is safe there (its backward reads the additive mask the graph built, not these tensors).

    The marker mask of a sliding window layer (``_marker_mask``) starts ``W`` real positions before ``window_anchor``:
    ``before`` (the visible prefix) for a ``<decode>`` marker and a pad, the first real position of its chunk for an
    ``</encode>`` marker. ``before`` itself stays the visible prefix (``marker_split_layout``: the conv layers read it).
    """
    _STATE.clear()
    if is_marker is None:
        return
    if static and (encode is not None or copies is not None or side_flex):
        # Flex block masks are new objects every micro-batch (torch.compile path): a captured graph would freeze them.
        raise ValueError("marker split: CUDA graph static buffers cannot hold encode block masks")
    signature =(num_real, tuple(is_marker.shape), visible is not None, str(is_marker.device))
    if static and _CAPTURED is not None and _CAPTURED != signature:
        raise RuntimeError(
            f"marker layout (num_real, [batch, L], markers last, device) = {signature} differs from the one "
            f"the attention CUDA graphs captured, {_CAPTURED}: the graphs would read stale tensors"
        )
    global _EVER_SET
    _EVER_SET = True
    keep = _static if static else (lambda name, value: value)
    b, length = is_marker.shape
    num_markers = length - num_real
    assert 0 < num_markers < length, (length, num_real)
    if visible is not None:
        pad = ~is_marker[:, num_real:]
        torch._assert_async((~pad | (visible == num_real)).all())
        visible = visible.masked_fill(pad, 0)
        real_visible = _real_visible(num_real, visible, window)
        own = torch.eye(num_markers, dtype=torch.bool, device=is_marker.device)[None].expand(b, -1, -1)
        before = keep("before", visible)
        _STATE.update(perm=None, inv=None, before=before, num_real=num_real, bool_masks={}, masks={},
                      static=static, signature=signature)
        if copies is not None and side_flex:
            assert window is None, '--chunk-mlm-copy-flex does not support --chunk-marker-window'
            _STATE["side_block_mask"] = side_block_mask(visible, num_real, copies, chunk)
        else:
            mask = torch.cat([real_visible, own], dim=2)
            if copies is not None:
                mask = _with_copies(mask, num_real, copies, chunk)
            _STATE["mask"] = keep("mask", mask)
        # Sliding window anchor of every marker (the window ends before it, starts W before this): its visible prefix,
        # or for an </encode> the first real position of its chunk (marker m routes chunk m, real [chunk m, chunk (m+1))).
        # Without encode chunks it is the same tensor as ``before`` (the run-long one with static=True).
        anchor = before
        bounds = None
        if chunk_ids is not None:
            assert encode is not None and unit is None and copies is None, \
                'chunk_ids (variable chunks) are for encode chunks without --chunk-bidir-encode-unit span / MLM copies'
            bounds = chunk_bounds(chunk_ids, num_markers)
        if encode is not None and unit is None:
            first = bounds[1] if bounds is not None else torch.arange(num_markers, device=visible.device)[None] * chunk
            anchor = torch.where(encode, first, visible)
        _STATE.update(window_anchor=anchor, window_masks={}, encode=encode, chunk=chunk,
                      has_copies=copies is not None, unit=unit, bounds=bounds)
        if encode is not None:
            _STATE["block_mask"] = encode_block_mask(encode, num_real, chunk, unit=unit, bounds=bounds)
            _STATE["block_masks"] = {}
    else:
        assert encode is None and copies is None, "bidirectional encode chunks need the markers stored last"
        # Exactly M markers per sample (async check: no host sync).
        torch._assert_async((is_marker.sum(dim=1) == num_markers).all())
        # Stable sort: real positions first, then markers, both in position order.
        perm = torch.sort(is_marker.to(torch.uint8), dim=1, stable=True).indices  # [b, L]
        inv = torch.argsort(perm, dim=1)
        marker_pos = perm[:, num_real:]  # [b, M]
        before = keep("before", marker_pos - torch.arange(num_markers, device=is_marker.device))  # real positions before marker m
        real_visible = _real_visible(num_real, before, window)
        own = torch.eye(num_markers, dtype=torch.bool, device=is_marker.device)[None].expand(b, -1, -1)
        _STATE.update(
            perm=keep("perm", perm.t().contiguous()),  # [L, b]
            inv=keep("inv", inv.t().contiguous()),
            before=before,  # [b, M]
            mask=keep("mask", torch.cat([real_visible, own], dim=2)),  # [b, M, R + M]
            num_real=num_real,
            bool_masks={},
            masks={},
            window_anchor=before,  # sliding window: the W real positions before each marker
            window_masks={},
            has_copies=False,
            static=static,
            signature=signature,
        )
    if static:
        _TRAIN_STATE.clear()
        _TRAIN_STATE.update(_STATE)


def _bool_mask(before: torch.Tensor, num_real: int, window: Optional[int]) -> torch.Tensor:
    """``[b, M, R + M]`` keys each marker attends to: the real positions before it (the last ``window``
    of them when ``window`` is set) and itself. (The marker mask without encode chunks or ``--chunk-marker-window``;
    kept as the reference of the HF converter tests.)"""
    b, num_markers = before.shape
    pos = torch.arange(num_real, device=before.device)[None, None, :]
    real_visible = pos < before[:, :, None]
    if window is not None:
        real_visible &= pos >= (before[:, :, None] - window)
    own = torch.eye(num_markers, dtype=torch.bool, device=before.device)[None].expand(b, -1, -1)
    return torch.cat([real_visible, own], dim=2)


def chunk_bounds(chunk_ids: torch.Tensor, num_markers: int):
    """``(chunk_ids, start, end)`` of variable chunks: ``chunk_ids [b, R]`` the chunk of each real token (non-decreasing,
    every chunk non-empty), ``start`` / ``end`` ``[b, M]`` the first / last real position of each chunk."""
    b, num_real = chunk_ids.shape
    pos = torch.arange(num_real, device=chunk_ids.device).expand(b, -1)
    start = torch.full((b, num_markers), num_real, dtype=torch.long, device=chunk_ids.device)
    start = start.scatter_reduce(1, chunk_ids, pos, reduce="amin")
    end = torch.full((b, num_markers), -1, dtype=torch.long, device=chunk_ids.device)
    end = end.scatter_reduce(1, chunk_ids, pos, reduce="amax")
    torch._assert_async((end >= start).all())  # every chunk holds at least one real token (no host sync)
    return chunk_ids.long().contiguous(), start.contiguous(), end.contiguous()


def var_encode_mask_mod(encode: torch.Tensor, bounds, window: Optional[int] = None):
    """``encode_mask_mod`` / ``encode_window_mask_mod`` for variable chunks (``chunk_bounds``): an encode-chunk token
    sees its whole chunk ``[start, end]`` (and, with a sliding ``window``, the ``window`` real positions before the
    chunk's first token); a decode-chunk token stays causal (``[q - window, q]``)."""
    cid, start, end = bounds

    def mask_mod(b, h, q, k):
        qc = cid[b, q]
        enc = encode[b, qc]
        if window is None:
            return (k <= q) | ((cid[b, k] == qc) & enc)
        lo = torch.where(enc, start[b, qc], q) - window
        hi = torch.where(enc, end[b, qc], q)
        return (k >= lo) & (k <= hi)

    return mask_mod


def encode_mask_mod(encode: torch.Tensor, chunk: int):
    """FlexAttention ``mask_mod``: causal, plus the rest of the query's chunk when that chunk is an encode chunk."""

    def mask_mod(b, h, q, k):
        qc = q // chunk
        return (k <= q) | ((k // chunk == qc) & encode[b, qc])

    return mask_mod


def span_mask_mod(unit: torch.Tensor, chunk: int, window: Optional[int] = None):
    """FlexAttention ``mask_mod`` of ``--chunk-bidir-encode-unit span``: ``unit [b, R // chunk]`` is the first chunk of
    every encode chunk's run (-1 for decode). Causal, plus the rest of the query's run when it is an encode run. With a
    sliding ``window``: a key at most ``window`` real positions away, on the left, or on the right inside the run."""

    def mask_mod(b, h, q, k):
        u = unit[b, q // chunk]
        same = (u >= 0) & (unit[b, k // chunk] == u)
        if window is None:
            return (k <= q) | same
        return ((k <= q) & (q - k <= window)) | (same & (k > q) & (k - q <= window))

    return mask_mod


def encode_window_mask_mod(encode: torch.Tensor, chunk: int, window: int):
    """``encode_mask_mod`` of a sliding window layer (left window ``window``): a decode-chunk token sees
    ``[q - window, q]``; an encode-chunk token the window of its chunk's first token plus the rest of the chunk,
    ``[start - window, start + chunk - 1]``."""

    def mask_mod(b, h, q, k):
        qc = q // chunk
        enc = encode[b, qc]
        start = qc * chunk
        lo = torch.where(enc, start, q) - window
        hi = torch.where(enc, start + chunk - 1, q)
        return (k >= lo) & (k <= hi)

    return mask_mod


def encode_block_mask(encode: torch.Tensor, num_real: int, chunk: int, window: Optional[int] = None,
                      unit: Optional[torch.Tensor] = None, bounds=None):
    """Block mask ``[batch, 1, R, R]`` of ``encode_mask_mod`` (built once per micro-batch, shared by every layer), or of
    ``encode_window_mask_mod`` with a sliding ``window`` (once per micro-batch and window)."""
    from torch.nn.attention.flex_attention import create_block_mask

    assert bounds is not None or encode.shape[1] * chunk == num_real, (tuple(encode.shape), chunk, num_real)
    build = create_block_mask
    if encode.is_cuda:
        # One compiled builder for the run (create_block_mask(_compile=True) is deprecated and wraps anew per call).
        if "bm" not in _FLEX:
            _FLEX["bm"] = torch.compile(create_block_mask)
        build = _FLEX["bm"]
    if bounds is not None:
        mod = var_encode_mask_mod(encode, bounds, window)
    elif unit is not None:
        mod = span_mask_mod(unit, chunk, window)
    else:
        mod = encode_mask_mod(encode, chunk) if window is None else encode_window_mask_mod(encode, chunk, window)
    return build(mod, B=encode.shape[0], H=None, Q_LEN=num_real, KV_LEN=num_real, device=encode.device)


def flex_real_attention(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, block_mask, scale: float) -> torch.Tensor:
    """Real-token attention ``[R, b, heads, d]`` (sbhd, GQA) under ``block_mask``; returns ``[R, b, heads * d]``."""
    from torch.nn.attention.flex_attention import flex_attention

    if q.is_cuda:
        if "fn" not in _FLEX:
            _FLEX["fn"] = torch.compile(flex_attention, dynamic=False)
        fn = _FLEX["fn"]
    else:
        fn = flex_attention  # eager reference (unit tests on the CPU)
    length, b, heads, d = q.shape
    qq, kk, vv = (x.permute(1, 2, 0, 3) for x in (q, k, v))  # [b, heads or groups, R, d]
    o = fn(qq, kk, vv, block_mask=block_mask, scale=scale, enable_gqa=kk.shape[1] != heads)
    return o.permute(2, 0, 1, 3).reshape(length, b, heads * d)


def flex_side_attention(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, block_mask, scale: float) -> torch.Tensor:
    """Hidden-row queries ``q [S, b, heads, d]`` against all keys ``k, v [R + S, b, groups, d]`` under ``block_mask``
    (``side_block_mask``); returns ``[S, b, heads * d]``. The number of rows changes with the copy slots, so the
    compiled kernel keeps one entry per shape (the slot count is rounded, ``--chunk-mlm-copy-slot-round``)."""
    from torch.nn.attention.flex_attention import flex_attention

    if q.is_cuda:
        if "fn_side" not in _FLEX:
            import torch._dynamo

            torch._dynamo.config.cache_size_limit = max(torch._dynamo.config.cache_size_limit, 64)
            _FLEX["fn_side"] = torch.compile(flex_attention, dynamic=False)
        fn = _FLEX["fn_side"]
    else:
        fn = flex_attention  # eager reference (unit tests on the CPU)
    s, b, heads, d = q.shape
    qq, kk, vv = (x.permute(1, 2, 0, 3) for x in (q, k, v))
    o = fn(qq, kk, vv, block_mask=block_mask, scale=scale, enable_gqa=kk.shape[1] != heads)
    return o.permute(2, 0, 1, 3).reshape(s, b, heads * d)


def marker_split_active() -> bool:
    return "num_real" in _STATE


def check_marker_split_capture() -> None:
    """Raise if a CUDA graph is capturing attention while the marker layout would not survive the replays:
    no layout set now although the run uses one, or a layout not kept in run-long tensors (``static``).
    An evaluation's layout (``static=False``) is replaced by the last training layout first."""
    if _TRAIN_STATE and not (marker_split_active() and _STATE["static"]):
        _STATE.clear()
        _STATE.update(_TRAIN_STATE)
    if _EVER_SET and not marker_split_active():
        raise RuntimeError("CUDA graph capture of attention without the micro-batch's marker layout (set_marker_split)")
    if marker_split_active() and not _STATE["static"]:
        raise RuntimeError("CUDA graphs need set_marker_split(..., static=True): the graphs would read freed tensors")


def marker_split_layout():
    """Layout of the hidden markers of this micro-batch for mixers other than attention.

    Returns ``(num_real, before, perm, inv)``: ``before [b, M]`` is the number of real tokens before
    each marker (0 for pads); ``perm`` / ``inv`` ``[L, b]`` reorder the stored sequence to
    ``[real | markers]`` and back (both ``None`` when the markers are already stored last).
    """
    return _STATE["num_real"], _STATE["before"], _STATE["perm"], _STATE["inv"]



def _marker_mask(window: Optional[int], cache: bool = True) -> torch.Tensor:
    """``[b, M, R + M]`` marker mask of a layer: the full mask, or with a sliding ``window`` only the real positions
    from ``window_anchor - window`` on (cached per window). ``cache=False`` rebuilds the windowed mask from the layout
    tensors (CUDA graph capture: the graph must not read a cached tensor)."""
    if window is None:
        return _STATE["mask"]
    if not cache:
        num_real = _STATE["num_real"]
        lo = _STATE["window_anchor"] - window  # [b, M]
        pos = torch.arange(num_real, device=lo.device)[None, None, :]
        real = _STATE["mask"][:, :, :num_real] & (pos >= lo[:, :, None])
        return torch.cat([real, _STATE["mask"][:, :, num_real:]], dim=2)
    cache_ = _STATE["window_masks"]
    if window not in cache_:
        num_real = _STATE["num_real"]
        lo = _STATE["window_anchor"] - window  # [b, M]
        pos = torch.arange(num_real, device=lo.device)[None, None, :]
        mask = _STATE["mask"].clone()
        mask[:, :, :num_real] &= pos >= lo[:, :, None]
        cache_[window] = mask
    return cache_[window]


_allowed = _marker_mask  # the d3d9e3ceb name


def _additive_mask(groups: int, dtype: torch.dtype, window: Optional[int] = None) -> torch.Tensor:
    """``[b, 1, groups * M, R + M]`` additive mask (rows ``g * M + m``) in the attention dtype.

    Cached per micro-batch, except while a CUDA graph captures: the graph must rebuild it from the static layout
    on every replay, not read a tensor of the micro-batch it was captured on."""
    def build(cache: bool):
        allowed = _marker_mask(window, cache).repeat(1, groups, 1)[:, None]
        return torch.zeros(allowed.shape, dtype=dtype, device=allowed.device).masked_fill_(~allowed, float("-inf"))

    if torch.cuda.is_available() and torch.cuda.is_current_stream_capturing():
        return build(False)
    key = (groups, dtype, window)
    masks = _STATE["masks"]
    if key not in masks:
        masks[key] = build(True)
    return masks[key]


def _permute_tokens(x: torch.Tensor, index: torch.Tensor) -> torch.Tensor:
    """Reorder dim 0 of ``x [L, b, ...]`` per sample with ``index [L, b]``."""
    idx = index.reshape(index.shape + (1,) * (x.dim() - 2)).expand_as(x)
    return torch.gather(x, 0, idx)


def marker_split_attention(
    real_attention: Callable[[torch.Tensor, torch.Tensor, torch.Tensor], torch.Tensor],
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    scale: float,
    window: Optional[int] = None,
) -> torch.Tensor:
    """Attention of ``[L, b, heads, d]`` (sbhd) inputs with hidden markers; returns ``[L, b, heads * d]``.

    ``real_attention(q, k, v)`` is the causal attention on ``[R, b, heads, d]`` (no bias); with ``window`` (a sliding
    window layer, ``--window-size W,0``) it is this layer's window attention and the markers see the ``window`` real
    positions before them (bidirectional encode chunks: see the module docstring).
    """
    num_real = _STATE["num_real"]
    length, b, heads, d = query.shape
    if query.is_cuda and torch.cuda.is_current_stream_capturing():
        global _CAPTURED
        _CAPTURED = _STATE["signature"]
    groups = key.shape[2]
    rep = heads // groups
    num_markers = length - num_real

    perm = _STATE["perm"]
    q, k, v = (x if perm is None else _permute_tokens(x, perm) for x in (query, key, value))
    if window is not None and _STATE.get("has_copies"):
        raise NotImplementedError(
            "sliding window attention with MLM copies (--chunk-mlm-copies / --chunk-mlm-prob-all --chunk-mlm-mode copy) "
            "is not implemented")
    if "block_mask" in _STATE:
        # Bidirectional encode chunks: FlexAttention with the encode block mask (the plain causal kernel cannot).
        block_mask = _STATE["block_mask"]
        if window is not None:
            cache = _STATE["block_masks"]
            if window not in cache:
                cache[window] = encode_block_mask(_STATE["encode"], num_real, _STATE["chunk"], window,
                                                  unit=_STATE.get("unit"), bounds=_STATE.get("bounds"))
            block_mask = cache[window]
        out_real = flex_real_attention(q[:num_real], k[:num_real], v[:num_real], block_mask, scale)
    else:
        out_real = real_attention(q[:num_real], k[:num_real], v[:num_real])  # [R, b, heads * d]

    if "side_block_mask" in _STATE:
        # markers and MLM copies as FlexAttention queries on their block mask (--chunk-mlm-copy-flex)
        out_marker = flex_side_attention(q[num_real:], k, v, _STATE["side_block_mask"], scale)
        out = torch.cat([out_real, out_marker], dim=0)
        return out if perm is None else _permute_tokens(out, _STATE["inv"])

    # Markers as queries, GQA folded into the query length: [b, groups, rep * M, d]
    q_m = q[num_real:].view(num_markers, b, groups, rep, d).permute(1, 2, 3, 0, 4)
    q_m = q_m.reshape(b, groups, rep * num_markers, d)
    k_all = k.permute(1, 2, 0, 3)  # [b, groups, R + M, d]: real keys then the markers' own keys
    v_all = v.permute(1, 2, 0, 3)
    mask = _additive_mask(rep, query.dtype, window)
    o = None
    if q_m.is_cuda and not _STATE_CUDNN_FAILED:
        # cuDNN's fused kernel is ~3x faster than the default (sm80 mem-efficient) one for this shape. Name it alone:
        # with [CUDNN, EFFICIENT] PyTorch picks its own order and takes the slow kernel.
        try:
            with sdpa_kernel(SDPBackend.CUDNN_ATTENTION):
                o = F.scaled_dot_product_attention(q_m, k_all, v_all, attn_mask=mask, scale=scale)
        except torch.cuda.OutOfMemoryError:
            raise  # not a missing kernel: the fallback would only be slower
        except RuntimeError as error:
            _disable_cudnn(error)
    if o is None:
        o = F.scaled_dot_product_attention(q_m, k_all, v_all, attn_mask=mask, scale=scale)
    out_marker = o.view(b, groups, rep, num_markers, d).permute(3, 0, 1, 2, 4).reshape(num_markers, b, heads * d)

    out = torch.cat([out_real, out_marker], dim=0)
    return out if perm is None else _permute_tokens(out, _STATE["inv"])
