# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""Anchor / pooling functions for chunk routing (pure tensor functions).

Token ``t`` of chunk ``c = t // C`` is routed with the gate logits pooled at the chunk's anchor
``C * c - 1 - lead`` (strictly before the chunk starts, hence causal). Ported from Galvatron-LM
``chunk_router.py`` (commit a44ac0367); values are identical to its ``prefix_sum`` implementation.
"""

from typing import Optional, Tuple

import torch
import torch.nn.functional as F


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
    clipped at position 0 (fp64 prefix sums, as Galvatron). Rows with a negative anchor take the
    logits of position 0 and are flagged in ``shared_only`` (``[S, B]`` bool); the caller must
    mask them (shared experts only).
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
