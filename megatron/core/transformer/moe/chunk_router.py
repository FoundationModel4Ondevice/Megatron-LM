# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""Chunk routing: anchor / pooling functions and ``ChunkTopKRouter``.

Token ``t`` of chunk ``c = t // C`` is routed with the gate logits pooled at the chunk's anchor
``C * c - 1 - lead`` (strictly before the chunk starts, hence causal). Ported from Galvatron-LM
``chunk_router.py`` (commit a44ac0367); values are identical to its ``prefix_sum`` implementation.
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
    z-loss, aux losses, expert bias and the first-MoE-layer expert-load metric skip them, then
    gives them zero probs and a round-robin set of ``k`` experts. The balance statistics count per
    token row, so each routed chunk counts ``C`` times (Galvatron convention).

    Ported from Galvatron-LM ``ChunkTopKRouter`` without two-stage routing, token weights, loop
    reuse, external anchors or document starts.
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

    def gating(self, input: torch.Tensor):
        """Gate logits ``[S, B, E]`` pooled at each token's anchor; shared-only rows are 0 with no
        gradient."""
        assert input.dim() == 3, f"chunk routing needs [S, B, H] input, got {tuple(input.shape)}"
        logits = super().gating(input)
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
        if seq_length % self.chunk_size != 0:
            raise ValueError(
                f"sequence length {seq_length} is not a multiple of moe_chunk_size {self.chunk_size}"
            )
        anchor = chunk_anchor_positions(seq_length, self.chunk_size, self.chunk_lead, input.device)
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
