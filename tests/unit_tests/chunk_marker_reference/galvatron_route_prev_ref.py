# Reference copy (test fixture, do not edit): functions copied verbatim from Galvatron-LM commit
# a44ac0367 (/groups/AI-LMM/users/taehwak.kwon/workspace/Galvatron-LM):
#   megatron/training/chunk_markers.py           router_anchors, regular_marker_anchors
#   megatron/core/transformer/moe/chunk_router.py external_chunk_boundaries, gather_anchor_logits
# Used by tests/unit_tests/transformer/moe/test_marker_route_prev.py (route_prev_01: --chunk-marker-route
# prev --chunk-marker-first shared_only --moe-chunk-external-anchors).
from functools import lru_cache
from typing import Optional

import torch

from tests.unit_tests.chunk_marker_reference.galvatron_chunk_markers_ref import marker_anchors


def router_anchors(anchors: torch.Tensor, first: str = 'own', first_row: int = 0) -> torch.Tensor:
    """Anchors ``[seq, batch]`` for ``chunk_router.set_external_chunk_anchors``.

    Every placement puts the first marker of a sample at position 0 (``first_row`` = ``S`` when the markers are stored
    last, ``--chunk-marker-move-last``). With ``first='shared_only'``
    (``--chunk-marker-first``) that row gets anchor ``-1``: the chunk router computes the marker on
    the shared experts alone. Returns a new tensor, so a cached input (``regular_marker_anchors``)
    is left as it is.
    """
    if first == 'own':
        return anchors
    if first != 'shared_only':
        raise ValueError(f"chunk marker first must be 'own' or 'shared_only', got {first!r}")
    out = anchors.clone()
    out[first_row] = -1
    return out


@lru_cache(maxsize=4)
def regular_marker_anchors(
    batch_size: int, seq_length: int, interval: int, route: str, device_str: str
) -> torch.Tensor:
    """Router anchors ``[seq, batch]`` for regular markers (one at every multiple of ``interval + 1``),
    for ``chunk_router.set_external_chunk_anchors``."""
    is_marker = torch.zeros(1, seq_length, dtype=torch.bool, device=device_str)
    is_marker[0, :: interval + 1] = True
    anchors = marker_anchors(is_marker, route)[0]
    return anchors.unsqueeze(1).expand(seq_length, batch_size).contiguous()


def external_chunk_boundaries(
    anchors: torch.Tensor, stats_rows: Optional[int] = None, docs: Optional[torch.Tensor] = None
) -> torch.Tensor:
    """``[seq - 1, bsz]`` bool: the routed chunk boundaries of external ``anchors`` ``[seq, bsz]`` (row ``i`` is the
    boundary between rows ``i`` and ``i + 1``).

    A boundary is wherever the anchor changes (the pads at the end of a sample keep the last anchor and add none).
    Shared-only rows (anchor -1) hold no routed experts: the boundary after one loads nothing it could reuse, and the
    boundary into one (into the pads of an SFT row, or into the first marker of the next packed conversation) loads
    nothing; neither is counted. In pre-training the only -1 row is a sample's first marker. ``stats_rows``: the
    markers are stored after the real rows; the marker rows follow each other with one anchor each (route prev),
    which would count a boundary between every two of them (and between the last real token and the first marker),
    so only the transitions between real rows are chunk boundaries. ``docs`` (``[seq, bsz]`` document ids of a packed
    SFT row): only the transitions inside a document count. Between two packed conversations the anchor changes too
    (with ``--sft-marker-method boundary`` the next conversation starts on its own first marker, not on -1), but the
    two conversations are unrelated: no runtime switches from one to the other.
    """
    change = (anchors[1:] != anchors[:-1]) & (anchors[:-1] >= 0) & (anchors[1:] >= 0)
    if docs is not None:
        change &= docs[1:] == docs[:-1]
    if stats_rows is not None:
        change[stats_rows - 1:] = False
    return change


def gather_anchor_logits(logits: torch.Tensor, anchors: torch.Tensor) -> torch.Tensor:
    """Gate logits ``[S, B, E]`` at per-sample anchors ``[S, B]`` (``moe_chunk_external_anchors``).

    Every position of a chunk reads its anchor, so the backward pass accumulates the gradients of
    the whole chunk into one row (``scatter_add_``; deterministic under
    ``torch.use_deterministic_algorithms``).
    """
    return logits.gather(0, anchors.unsqueeze(-1).expand_as(logits))

