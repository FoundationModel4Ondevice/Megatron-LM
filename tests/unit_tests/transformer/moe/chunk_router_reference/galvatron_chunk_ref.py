# Reference copy (test fixture, do not edit): functions copied verbatim from
#   /groups/AI-LMM/users/taehwak.kwon/workspace/Galvatron-LM/megatron/core/transformer/moe/chunk_router.py
# Galvatron-LM commit a44ac0367. Used by test_chunk_router.py for torch.equal differential tests.
from typing import Optional

import torch
import torch.nn.functional as F


def chunk_anchor_positions(
    seq_length: int, chunk_size: int, lead: int, device: Optional[torch.device] = None
) -> torch.Tensor:
    """Return the anchor position ``C * (t // C) - 1 - lead`` of every token ``t``.

    A negative value means the token's chunk has no anchor (shared-only chunk).
    """
    positions = torch.arange(seq_length, device=device)
    return (positions // chunk_size) * chunk_size - 1 - lead



def pool_anchor_logits(
    logits: torch.Tensor,
    anchor: torch.Tensor,
    chunk_size: int,
    pooling: str,
    mean_impl: str = "prefix_sum",
) -> torch.Tensor:
    """Pool gate logits ``[S, B, E]`` at every token's anchor, returning ``[S, B, E]``.

    Tokens with a negative anchor get the logits of position 0; the caller masks them.
    ``mean_impl`` (``moe_chunk_mean_impl``) picks how ``mean`` pooling is computed; both
    implementations give the same values up to fp64 rounding. ``window_sum`` requires the anchors
    of ``chunk_anchor_positions`` (one per chunk); ``prefix_sum`` and ``last`` take any anchors.
    """
    if pooling == "last":
        return logits.index_select(0, anchor.clamp(min=0))
    if pooling != "mean":
        raise ValueError(f"Unknown moe_chunk_pooling: {pooling}")
    if mean_impl == "prefix_sum":
        return _mean_from_prefix_sums(logits, anchor, chunk_size)
    if mean_impl == "window_sum":
        return _mean_from_window_sums(logits, anchor, chunk_size)
    raise ValueError(f"Unknown moe_chunk_mean_impl: {mean_impl}")


def _mean_from_prefix_sums(
    logits: torch.Tensor, anchor: torch.Tensor, chunk_size: int
) -> torch.Tensor:
    """Mean over ``[anchor - C + 1, anchor]`` (clipped at 0) as a difference of prefix sums.

    The cumsum runs along dim 0, which ATen executes as a single thread block that walks the
    ``S`` positions one by one, in the backward pass as well.
    """
    # Mean over [anchor - C + 1, anchor] from prefix sums, prefix[i] = sum(logits[:i]), taken in
    # fp64: in fp32 the difference of two prefixes of size ~|logit| * S loses about 1e-4 per
    # window at S = 8192, enough to flip near-tied top-k decisions.
    prefix = F.pad(logits.to(torch.float64).cumsum(dim=0), (0, 0, 0, 0, 1, 0))
    hi = anchor.clamp(min=0) + 1
    lo = (anchor - chunk_size + 1).clamp(min=0)
    window = (hi - lo).to(prefix.dtype).view(-1, 1, 1)
    pooled = (prefix.index_select(0, hi) - prefix.index_select(0, lo)) / window
    return pooled.to(logits.dtype)


def _mean_from_window_sums(
    logits: torch.Tensor, anchor: torch.Tensor, chunk_size: int
) -> torch.Tensor:
    """Mean over ``[anchor - C + 1, anchor]`` (clipped at 0), summing each chunk's window directly.

    ``anchor`` must hold the per-token anchors of ``chunk_anchor_positions`` (one anchor for all
    tokens of a chunk); only every ``C``-th entry is read. Consecutive chunk anchors are ``C``
    apart, so the windows of different chunks are disjoint: every window is gathered once and
    summed, in parallel.
    """
    seq_length = logits.shape[0]
    if logits.dim() != 3 or anchor.shape != (seq_length,):
        raise ValueError(
            f"window_sum mean pooling expects [S, B, E] logits and [S] anchors, got "
            f"{tuple(logits.shape)} and {tuple(anchor.shape)}"
        )
    # [num_chunks, C] window positions, ascending; a negative anchor reads position 0, as in 'last'.
    chunk_anchor = anchor[::chunk_size, None].clamp(min=0)
    positions = chunk_anchor - torch.arange(chunk_size - 1, -1, -1, device=anchor.device)
    valid = positions >= 0
    # fp64 from the gather to the final cast, as in prefix_sum: the window sums and, in the
    # backward pass, the gradients each position collects keep only the final rounding.
    window = logits.to(torch.float64).index_select(0, positions.clamp(min=0).flatten())
    window = window.view(*positions.shape, *logits.shape[1:]) * valid[:, :, None, None]
    pooled = window.sum(dim=1) / valid.sum(dim=1)[:, None, None]
    # Every token of a chunk takes the chunk's mean. repeat_interleave copies, so the result is
    # contiguous even when the sequence is a single chunk.
    pooled = pooled.repeat_interleave(chunk_size, dim=0)
    if pooled.shape[0] != seq_length:
        pooled = pooled[:seq_length]
    return pooled.to(logits.dtype)
