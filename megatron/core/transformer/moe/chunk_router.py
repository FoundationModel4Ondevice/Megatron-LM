# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""Chunk routing: anchor / pooling functions and ``ChunkTopKRouter``.

Token ``t`` of chunk ``c = t // C`` is routed with the gate logits pooled at the chunk's anchor
``C * c - 1 - lead`` (strictly before the chunk starts, hence causal). Ported from Galvatron-LM
``chunk_router.py`` (commit a44ac0367); values are identical to its ``prefix_sum`` implementation.

External anchors (``moe_chunk_external_anchors``, the <chunk> marker routing of route_prev_01):
the data path sets one anchor per row for each micro-batch (``set_external_chunk_anchors``; for the
regular hidden markers ``marker_route_prev_anchors`` builds them from the marker layout) and each
row is routed with the gate logits at its anchor. Anchor -1 = shared experts only.
"""

from typing import Optional, Tuple

import torch
import torch.nn.functional as F

from megatron.core.inference.utils import InferenceMode
from megatron.core.packed_seq_params import PackedSeqParams
from megatron.core.transformer.moe.router import TopKRouter


def chunk_anchor_positions(
    seq_len: int, chunk_size: int, lead: int, device: Optional[torch.device] = None
) -> torch.Tensor:
    """Anchor ``C * (t // C) - 1 - lead`` of every token ``t``, ``[S]`` long; negative = no anchor
    (shared-only chunk)."""
    positions = torch.arange(seq_len, device=device)
    return (positions // chunk_size) * chunk_size - 1 - lead


def pool_anchor_logits(
    logits: torch.Tensor, chunk_size: int, lead: int, pooling: str
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Pool gate logits ``[S, B, E]`` at each token's anchor.

    ``last``: logits at the anchor. ``mean``: mean over the ``C`` positions ending at the anchor,
    clipped at position 0 (fp64 prefix sums, as Galvatron). Rows with a negative anchor are flagged
    in ``shared_only`` (``[S, B]`` bool) and hold a PLACEHOLDER (``last``: the logits of position 0;
    ``mean``: the window clipped to ``[0, 0]``, i.e. also position 0). The placeholder values are
    meaningless, but they are still in the autograd graph: any loss on them sends gradient into
    position 0 (C = 16 mean: d sum(pooled) / d logits[0] = 17 instead of 1). The caller must cut
    them (``pool_routing_logits`` does: zero fill without gradient) and give those rows zero probs.
    """
    anchor = chunk_anchor_positions(logits.shape[0], chunk_size, lead, logits.device)
    if pooling == "last":
        pooled = logits.index_select(0, anchor.clamp(min=0))
    elif pooling == "mean":
        prefix = F.pad(logits.to(torch.float64).cumsum(dim=0), (0, 0, 0, 0, 1, 0))
        hi = anchor.clamp(min=0) + 1
        lo = (anchor - chunk_size + 1).clamp(min=0)
        window = (hi - lo).to(prefix.dtype).view(-1, 1, 1)
        pooled = ((prefix.index_select(0, hi) - prefix.index_select(0, lo)) / window).to(
            logits.dtype
        )
    else:
        raise ValueError(f"Unknown moe_chunk_pooling: {pooling}")
    shared_only = (anchor < 0).unsqueeze(1).expand(logits.shape[0], logits.shape[1])
    return pooled, shared_only


def pool_routing_logits(
    logits: torch.Tensor, chunk_size: int, lead: int, pooling: str
) -> Tuple[torch.Tensor, torch.Tensor]:
    """``pool_anchor_logits`` with the shared-only placeholders cut: those rows become 0 and pass
    no gradient back (``masked_fill``), so position 0 gets only its legitimate gradient (from the
    rows that really anchor on it). Returns ``(pooled [S, B, E], shared_only [S, B])``."""
    pooled, shared_only = pool_anchor_logits(logits, chunk_size, lead, pooling)
    return pooled.masked_fill(shared_only.unsqueeze(-1), 0.0), shared_only


# Anchors [seq, batch] (long, storage order) of the micro-batch being run, set by the data path
# (pretrain_gpt._insert_chunk_markers) before the forward; every MoE layer of that forward reads it.
# Module-level like the marker layout (marker_attention.get_marker_layout): PP = 1, no CUDA graphs,
# and the regular placement gives the same tensor every micro-batch, so activation recompute in a
# later backward reads the same anchors.
_EXTERNAL_ANCHORS: Optional[torch.Tensor] = None


def set_external_chunk_anchors(anchors: Optional[torch.Tensor]) -> None:
    """Set (or clear with ``None``) the anchors ``[seq, batch]`` (long) of the next forward.

    Row ``r`` (storage order, as the router input) is routed with the gate logits at row
    ``anchors[r]`` of the same sample; ``-1`` = shared experts only."""
    global _EXTERNAL_ANCHORS
    if anchors is not None:
        assert anchors.dim() == 2 and anchors.dtype == torch.long, (
            "external anchors must be [seq, batch] long, got "
            f"{anchors.dtype} {tuple(anchors.shape)}"
        )
    _EXTERNAL_ANCHORS = anchors


def get_external_chunk_anchors() -> Optional[torch.Tensor]:
    return _EXTERNAL_ANCHORS


def marker_route_prev_anchors(
    is_marker: torch.Tensor,
    before: torch.Tensor,
    num_real: int,
    perm: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Route-prev anchors ``[L, b]`` (long, storage order) of a hidden-marker layout
    (``marker_attention.MarkerLayout``: ``is_marker [b, L]``, ``before [b, M]`` = real tokens before
    marker ``m``, ``num_real`` = ``R``, ``perm`` = ``None`` when the markers are stored last, else
    ``[L]`` / ``[L, b]`` storage rows of ``[real | markers]`` in position order).

    * a real token of chunk ``m`` (``before[m] <= j < before[m + 1]``) -> the row of marker ``m``
      (the chunk's own marker: hidden from real tokens, it sees only chunks ``< m``);
    * marker ``m >= 1`` -> the row of marker ``m - 1`` (route prev);
    * marker 0 -> ``-1`` (shared experts only); a real token before the first marker, if any -> -1.

    Equals Galvatron ``router_anchors(marker_anchors(is_marker, 'prev'), 'shared_only')``
    (interleaved) and ``router_anchors(insert_variable_chunk_markers_last(route='prev') anchors,
    'shared_only', first_row=S)`` (stored last), transposed to ``[L, b]``.
    """
    b, length = is_marker.shape
    num_markers = length - num_real
    dev = is_marker.device
    before = before.to(device=dev, dtype=torch.long).expand(b, num_markers).contiguous()
    if perm is None:
        real_rows = torch.arange(num_real, device=dev).expand(b, -1)
        marker_rows = torch.arange(num_real, length, device=dev).expand(b, -1)
    else:
        p = perm if perm.dim() == 2 else perm[:, None].expand(length, b)
        p = p.t()
        real_rows, marker_rows = p[:, :num_real], p[:, num_real:]
    j = torch.arange(num_real, device=dev).expand(b, -1).contiguous()
    chunk = torch.searchsorted(before, j, right=True) - 1  # [b, R] marker m with before[m] <= j
    none = torch.full_like(chunk, -1)
    real_anchor = torch.where(chunk >= 0, marker_rows.gather(1, chunk.clamp(min=0)), none)
    prev = torch.cat([torch.full_like(marker_rows[:, :1], -1), marker_rows[:, :-1]], dim=1)
    anchors = torch.empty(b, length, dtype=torch.long, device=dev)
    anchors.scatter_(1, real_rows, real_anchor)
    anchors.scatter_(1, marker_rows, prev)
    return anchors.t().contiguous()


def gather_anchor_logits(
    logits: torch.Tensor, anchors: torch.Tensor
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Gate logits ``[S, B, E]`` at per-row anchors ``[S, B]`` (Galvatron ``gather_anchor_logits``).

    Rows with anchor -1 (``shared_only``, returned ``[S, B]`` bool) are 0 and pass no gradient
    (the gather would read row 0 for them; ``masked_fill`` cuts that, as
    ``pool_routing_logits``)."""
    shared_only = anchors < 0
    pooled = logits.gather(0, anchors.clamp(min=0).unsqueeze(-1).expand_as(logits))
    return pooled.masked_fill(shared_only.unsqueeze(-1), 0.0), shared_only


def round_robin_routing_map(
    num_rows: int, num_experts: int, topk: int, device: torch.device
) -> torch.Tensor:
    """Bool ``[num_rows, E]`` map giving row ``r`` the experts ``r*k, ..., r*k + k - 1`` (mod E).

    Shared-only rows still need ``k`` experts (the dispatcher sizes its buffers for k per row);
    with zero probs they add nothing to the output, and spreading them keeps any one expert from
    receiving all of them (Galvatron ``_shared_only_routing_map``)."""
    rows = torch.arange(num_rows, device=device)[:, None]
    offset = (torch.arange(num_experts, device=device) - rows * topk) % num_experts
    return offset < topk


class ChunkTopKRouter(TopKRouter):
    """``TopKRouter`` that routes every chunk of ``moe_chunk_size`` tokens from an earlier anchor.

    ``gating`` pools the gate logits ``[S, B, E]`` over the sequence at each token's anchor (every
    token row of a chunk carries the chunk's pooled logits) and cuts the shared-only rows.
    ``forward`` passes those rows to the stock ``routing`` as padding (``padding_mask=True``), so
    z-loss, aux losses, expert bias, the global-batch Quantile Balancing (K3) histogram and the
    first-MoE-layer expert-load metric skip them, then
    gives them zero probs and a round-robin set of ``k`` experts. The balance statistics count per
    token row, so each routed chunk counts ``C`` times (Galvatron convention).

    With ``moe_chunk_external_anchors`` the pooling is replaced by a gather at per-row anchors set
    by the data path (``set_external_chunk_anchors``): every row whose anchor is >= 0 (real tokens
    and markers 1.. of the marker routing) counts in the statistics, rows with anchor -1 (the first
    marker of each sample) are shared-only as above (Galvatron ``--chunk-marker-first
    shared_only``).

    Ported from Galvatron-LM ``ChunkTopKRouter`` without two-stage routing, token weights, loop
    reuse or document starts.
    """

    def __init__(self, config, pg_collection=None, is_mtp_layer: bool = False,
                 hash_moe_layer_threshold: Optional[int] = None) -> None:
        super().__init__(
            config=config,
            pg_collection=pg_collection,
            is_mtp_layer=is_mtp_layer,
            hash_moe_layer_threshold=hash_moe_layer_threshold,
        )
        if self.config.moe_chunk_size is None:
            raise ValueError("ChunkTopKRouter needs moe_chunk_size")
        if self.tp_group.size() > 1 or self.cp_group.size() > 1:
            raise ValueError("Chunk routing supports only TP = 1 and CP = 1 process groups.")
        self.chunk_size = self.config.moe_chunk_size
        self.chunk_lead = self.config.moe_chunk_lead
        self.chunk_pooling = self.config.moe_chunk_pooling
        self.external_anchors = self.config.moe_chunk_external_anchors

    @staticmethod
    def _external_anchors(shape) -> torch.Tensor:
        """The anchors set for this micro-batch, checked against the router input ``[S, B]``."""
        anchors = _EXTERNAL_ANCHORS
        if anchors is None or tuple(anchors.shape) != tuple(shape):
            raise RuntimeError(
                f"external chunk anchors {None if anchors is None else tuple(anchors.shape)} do "
                f"not match the router input {tuple(shape)} (set_external_chunk_anchors)"
            )
        return anchors

    def gating(self, input: torch.Tensor):
        """Gate logits ``[S, B, E]`` pooled at each token's anchor; shared-only rows are 0 with no
        gradient."""
        assert input.dim() == 3, f"chunk routing needs [S, B, H] input, got {tuple(input.shape)}"
        logits = super().gating(input)
        if self.external_anchors:
            pooled, _ = gather_anchor_logits(logits, self._external_anchors(logits.shape[:2]))
            return pooled
        pooled, _ = pool_routing_logits(logits, self.chunk_size, self.chunk_lead, self.chunk_pooling)
        return pooled

    def forward(
        self,
        input: torch.Tensor,
        padding_mask: Optional[torch.Tensor] = None,
        input_ids: Optional[torch.Tensor] = None,
        packed_seq_params: Optional[PackedSeqParams] = None,
    ):
        """Route by chunk.

        Args:
            input (torch.Tensor): ``[seq_length, bsz, hidden]``.
            padding_mask (torch.Tensor, optional): ``[seq_length, bsz]`` bool, True = padding
                (statistics only, like the stock router).
            packed_seq_params: must be None. Packed/flattened input (``[mbs*S, 1, H]``) would put
                chunk anchors across sample boundaries, so it is rejected (the training CLI also
                rejects sequence packing / varlen datasets with chunk routing).

        Returns:
            ``(probs, routing_map)``, both ``[seq_length * bsz, num_experts]``; shared-only rows
            have zero probs and a round-robin routing map.
        """
        if InferenceMode.is_active():
            raise RuntimeError(
                "Chunk routing has no inference path: positions are counted from the start of the "
                "router input, so KV-cache decode would silently drop the routed experts."
            )
        assert input.dim() == 3, f"chunk routing needs [S, B, H] input, got {tuple(input.shape)}"
        if packed_seq_params is not None:
            raise ValueError(
                "Chunk routing does not support packed (THD) input: chunk anchors are counted "
                "from the start of the router input and would cross sample boundaries."
            )
        seq_length, bsz = input.shape[:2]
        if self.external_anchors:
            # Marker routing: the rows are [real | markers] or interleaved; the anchors say which
            # row routes each one (no fixed chunk grid, so no divisibility check).
            shared_only = self._external_anchors((seq_length, bsz)) < 0
        else:
            if seq_length % self.chunk_size != 0:
                raise ValueError(
                    f"sequence length {seq_length} is not a multiple of moe_chunk_size "
                    f"{self.chunk_size}"
                )
            anchor = chunk_anchor_positions(
                seq_length, self.chunk_size, self.chunk_lead, input.device
            )
            shared_only = (anchor < 0)[:, None].expand(seq_length, bsz)
        stats_mask = shared_only if padding_mask is None else (padding_mask.bool() | shared_only)
        probs, routing_map = super().forward(
            input, padding_mask=stats_mask, input_ids=input_ids, packed_seq_params=packed_seq_params
        )
        num_experts = self.config.num_moe_experts
        assert routing_map.dtype == torch.bool and routing_map.shape == (
            seq_length * bsz,
            num_experts,
        ), f"chunk routing needs a bool [N, E] routing map, got {routing_map.dtype} {tuple(routing_map.shape)}"
        assert probs.shape == routing_map.shape, f"probs {tuple(probs.shape)}"
        rows = shared_only.reshape(-1, 1)
        probs = probs.masked_fill(rows, 0.0)
        spread = round_robin_routing_map(seq_length * bsz, num_experts, self.topk, routing_map.device)
        routing_map = torch.where(rows, spread, routing_map)
        return probs, routing_map
