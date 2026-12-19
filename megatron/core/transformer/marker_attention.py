# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Hidden ``<chunk>`` markers in self-attention (ported from Galvatron-LM
``megatron/core/transformer/marker_split_attention.py``, commit a44ac0367; the path route_prev_01 ran
with ``--chunk-marker-hide --chunk-marker-split-attention --chunk-marker-move-last``).

A hidden marker is invisible to every other position: on top of the causal mask, a key that is a
marker is masked for every query except the marker itself. So

* a real token attends causally to the real tokens before it (and itself), never to a marker;
* a marker attends to the real tokens before it and to itself, never to another marker.

``marker_hide_bias`` is that rule as an additive ``[b, 1, L, L]`` bias (the reference; Galvatron's
``variable_hidden_bias`` plus the causal part). TE then has to run the cuDNN ``post_scale_bias``
kernel. ``marker_split_attention`` computes the same attention without a bias, in two parts:

* real positions (in order) attend causally to real positions only: plain causal attention on a
  sequence without markers, which TE's flash kernel runs (``real_attention``);
* the ``M`` markers as queries against the ``R + M`` keys, with SDPA (cuDNN) and a small mask
  ``[b, M, R + M]``: the real keys before the marker and the marker's own key.

Storage layouts (``megatron/training/chunk_markers.py``): interleaved ``<chunk> t0..t15 <chunk> ..``
(the rows are permuted to ``[real | markers]`` around the attention and back) or ``move_last``
``[t0..tS-1 | m0..mM-1]`` (``--chunk-marker-move-last``: no permutation). Values are the same.

The layout of the current micro-batch (``MarkerLayout``) is set once per micro-batch by
``pretrain_gpt.forward_step`` (``set_marker_layout``) and read by every attention layer
(``get_marker_layout``); the MoE routing of the marker runs (C3) reads ``is_marker`` from it too.
Every sample of the regular placement has the same layout, so layouts are cached by shape.

Exclusive self-attention (XSA) is applied after this function, row by row with each row's own value
(markers included), exactly as in Galvatron: nothing marker-specific.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field
from typing import Callable, Dict, Optional, Union

import torch
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

_CUDNN_FAILED = False  # set when the cuDNN SDPA kernel is not available for these inputs
_CURRENT: Optional["MarkerLayout"] = None  # layout of the micro-batch being run
_CACHE: Dict[tuple, "MarkerLayout"] = {}


@dataclass
class MarkerLayout:
    """Hidden-marker layout of one micro-batch (shared by every attention layer).

    ``is_marker [b, L]`` in storage order; ``num_real`` = ``R``; ``before [b, M]`` = real tokens
    before marker ``m`` (in position order); ``perm`` / ``inv`` ``[L, b]`` reorder the stored rows
    to ``[real | markers]`` and back (``None`` when the markers are stored last); ``mask [b, M, R+M]``
    the keys each marker sees; ``split``: attention runs ``marker_split_attention`` (else the caller
    passes ``marker_hide_bias`` as an attention bias)."""

    is_marker: torch.Tensor
    num_real: int
    before: torch.Tensor
    perm: Optional[torch.Tensor]
    inv: Optional[torch.Tensor]
    mask: torch.Tensor
    split: bool = True
    masks: Dict[tuple, torch.Tensor] = field(default_factory=dict)  # additive masks by (rep, dtype)

    @property
    def move_last(self) -> bool:
        return self.perm is None


def build_marker_layout(
    is_marker: torch.Tensor,
    *,
    before: Optional[torch.Tensor] = None,
    split: bool = True,
) -> MarkerLayout:
    """Layout of ``is_marker [b, L]``. Markers stored last (``is_marker[:, R:]`` all true) need
    ``before [b, M]`` (the real tokens before each marker: its RoPE position for the regular
    placement); interleaved markers derive it from their storage positions."""
    b, length = is_marker.shape
    num_markers = int(is_marker[0].sum())
    num_real = length - num_markers
    assert 0 < num_markers < length, (length, num_markers)
    torch._assert_async((is_marker.sum(dim=1) == num_markers).all())
    dev = is_marker.device
    if bool(is_marker[:, num_real:].all()):
        # Markers stored last (Galvatron set_marker_split(visible=...)): no permutation.
        assert before is not None, "markers stored last need before (real tokens before each marker)"
        perm = inv = None
        before = before.to(device=dev, dtype=torch.long).expand(b, num_markers).contiguous()
    else:
        # Stable sort: real positions first, then markers, both in position order.
        p = torch.sort(is_marker.to(torch.uint8), dim=1, stable=True).indices  # [b, L]
        i = torch.argsort(p, dim=1)
        marker_pos = p[:, num_real:]  # [b, M]
        before = marker_pos - torch.arange(num_markers, device=dev)
        perm, inv = p.t().contiguous(), i.t().contiguous()  # [L, b]
        if bool((perm == perm[:, :1]).all()):
            perm, inv = perm[:, 0].contiguous(), inv[:, 0].contiguous()  # every sample alike: [L]
    pos = torch.arange(num_real, device=dev)[None, None, :]
    real_visible = pos < before[:, :, None]
    own = torch.eye(num_markers, dtype=torch.bool, device=dev)[None].expand(b, -1, -1)
    mask = torch.cat([real_visible, own], dim=2)  # [b, M, R + M]
    return MarkerLayout(is_marker, num_real, before, perm, inv, mask, split)


def regular_marker_layout(
    batch: int, interval: int, num_real: int, device, *, move_last: bool, split: bool = True
) -> MarkerLayout:
    """Cached layout of the regular placement (a marker before every ``interval`` real tokens), the
    same for every micro-batch of that shape."""
    key = (batch, interval, num_real, str(device), move_last, split)
    if key not in _CACHE:
        num_markers = num_real // interval
        length = num_real + num_markers
        is_marker = torch.zeros(batch, length, dtype=torch.bool, device=device)
        if move_last:
            is_marker[:, num_real:] = True
        else:
            is_marker[:, :: interval + 1] = True
        before = torch.arange(num_markers, device=device)[None] * interval
        _CACHE[key] = build_marker_layout(is_marker, before=before, split=split)
    return _CACHE[key]


def set_marker_layout(layout: Optional[MarkerLayout]) -> None:
    """Set (or clear with ``None``) the layout of the micro-batch about to run."""
    global _CURRENT
    _CURRENT = layout


def get_marker_layout() -> Optional[MarkerLayout]:
    """The layout of the current micro-batch, or ``None`` (no markers)."""
    return _CURRENT


def marker_split_active() -> bool:
    return _CURRENT is not None and _CURRENT.split


def marker_hide_bias(
    is_marker: torch.Tensor, dtype: torch.dtype = torch.float32, *, causal: bool = True
) -> torch.Tensor:
    """Reference additive bias ``[b, 1, L, L]`` (interleaved storage = position order): ``-inf``
    where the key is a marker and the query another position (Galvatron ``variable_hidden_bias``),
    plus ``-inf`` above the diagonal when ``causal`` (TE's causal mask makes that part redundant).
    ``[b, 1, L, L]`` is materialised: cuDNN's backward rejects ``11ss`` biases of this size."""
    b, length = is_marker.shape
    bias = torch.zeros(b, 1, length, length, dtype=dtype, device=is_marker.device)
    bias.masked_fill_(is_marker[:, None, None, :], float("-inf"))
    diag = is_marker.nonzero()
    bias[diag[:, 0], 0, diag[:, 1], diag[:, 1]] = 0
    if causal:
        upper = torch.ones(length, length, dtype=torch.bool, device=is_marker.device).triu(1)
        bias.masked_fill_(upper, float("-inf"))
    return bias


def _disable_cudnn(error: Exception) -> None:
    global _CUDNN_FAILED
    _CUDNN_FAILED = True
    warnings.warn(
        f"marker_split_attention: cuDNN SDPA failed for the marker queries ({error}); falling back "
        "to PyTorch's default SDPA kernel (~3x slower) for the rest of the process"
    )


def _additive_mask(layout: MarkerLayout, rep: int, dtype: torch.dtype) -> torch.Tensor:
    """``[b, 1, rep * M, R + M]`` additive mask (rows ``r * M + m``), cached in the layout."""
    key = (rep, dtype)
    if key not in layout.masks:
        allowed = layout.mask.repeat(1, rep, 1)[:, None]
        layout.masks[key] = torch.zeros(allowed.shape, dtype=dtype, device=allowed.device).masked_fill_(
            ~allowed, float("-inf")
        )
    return layout.masks[key]


def _permute_tokens(x: torch.Tensor, index: torch.Tensor) -> torch.Tensor:
    """Reorder dim 0 of ``x [L, b, ...]`` per sample with ``index [L, b]`` (Galvatron's version)."""
    idx = index.reshape(index.shape + (1,) * (x.dim() - 2)).expand_as(x)
    return torch.gather(x, 0, idx)


def _reorder(x: torch.Tensor, index: torch.Tensor) -> torch.Tensor:
    """``x [L, b, ...]`` reordered on dim 0 by ``index``: ``[L]`` (every sample alike) or
    ``[L, b]`` (per sample)."""
    if index.dim() == 1:
        return x.index_select(0, index)
    return _permute_tokens(x, index)


class _Permute(torch.autograd.Function):
    """Rows reordered by a permutation; the backward applies the inverse permutation. Unlike
    ``torch.gather`` (which keeps its input for the backward), nothing but the indices is saved:
    the attention inputs and output are not kept alive once more per layer."""

    @staticmethod
    def forward(ctx, x, index, inverse):
        ctx.inverse = inverse
        return _reorder(x, index)

    @staticmethod
    def backward(ctx, grad):
        return _reorder(grad, ctx.inverse), None, None


def sdpa_causal_attention(scale: float) -> Callable:
    """Causal attention ``[R, b, heads, d]`` (sbhd, GQA) -> ``[R, b, heads * d]`` with SDPA (the
    reference ``real_attention``; TE passes its flash kernel instead)."""

    def attn(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
        length, b, heads, d = q.shape
        qq, kk, vv = (x.permute(1, 2, 0, 3) for x in (q, k, v))
        rep = heads // kk.shape[1]
        if rep > 1:
            kk, vv = kk.repeat_interleave(rep, dim=1), vv.repeat_interleave(rep, dim=1)
        o = F.scaled_dot_product_attention(qq, kk, vv, is_causal=True, scale=scale)
        return o.permute(2, 0, 1, 3).reshape(length, b, heads * d)

    return attn


def marker_split_attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    is_marker: Union[torch.Tensor, MarkerLayout],
    *,
    real_attention: Optional[Callable] = None,
    scale: Optional[float] = None,
) -> torch.Tensor:
    """Attention of ``[L, b, heads, d]`` (sbhd, GQA: key/value ``[L, b, groups, d]``) inputs with
    hidden markers; returns ``[L, b, heads * d]`` in storage order.

    ``is_marker``: a ``MarkerLayout`` (or an interleaved ``is_marker [b, L]``, built here).
    ``real_attention(q, k, v)``: causal attention on the ``[R, b, ...]`` real rows (default: SDPA).
    ``scale``: softmax scale (default ``d ** -0.5``)."""
    layout = is_marker if isinstance(is_marker, MarkerLayout) else build_marker_layout(is_marker)
    length, b, heads, d = query.shape
    if scale is None:
        scale = d ** -0.5
    if real_attention is None:
        real_attention = sdpa_causal_attention(scale)
    num_real = layout.num_real
    groups = key.shape[2]
    rep = heads // groups
    num_markers = length - num_real

    perm, inv = layout.perm, layout.inv
    q, k, v = (x if perm is None else _Permute.apply(x, perm, inv) for x in (query, key, value))
    out_real = real_attention(q[:num_real], k[:num_real], v[:num_real])  # [R, b, heads * d]

    # Markers as queries, GQA folded into the query length: [b, groups, rep * M, d]
    q_m = q[num_real:].reshape(num_markers, b, groups, rep, d).permute(1, 2, 3, 0, 4)
    q_m = q_m.reshape(b, groups, rep * num_markers, d)
    k_all = k.permute(1, 2, 0, 3)  # [b, groups, R + M, d]: real keys then the markers' own keys
    v_all = v.permute(1, 2, 0, 3)
    mask = _additive_mask(layout, rep, query.dtype)
    o = None
    if q_m.is_cuda and q_m.dtype in (torch.float16, torch.bfloat16) and not _CUDNN_FAILED:
        # cuDNN's fused kernel is ~3x faster than the default (sm80 mem-efficient) one for this
        # shape. Name it alone: with [CUDNN, EFFICIENT] PyTorch picks its own order.
        try:
            with sdpa_kernel(SDPBackend.CUDNN_ATTENTION):
                o = F.scaled_dot_product_attention(q_m, k_all, v_all, attn_mask=mask, scale=scale)
        except torch.cuda.OutOfMemoryError:
            raise
        except RuntimeError as error:
            _disable_cudnn(error)
    if o is None:
        o = F.scaled_dot_product_attention(q_m, k_all, v_all, attn_mask=mask, scale=scale)
    out_marker = (
        o.view(b, groups, rep, num_markers, d).permute(3, 0, 1, 2, 4).reshape(num_markers, b, heads * d)
    )
    out = torch.cat([out_real, out_marker.to(out_real.dtype)], dim=0)
    return out if perm is None else _Permute.apply(out, inv, perm)
