# Reference copy (test fixture, do not edit): functions copied verbatim from
#   /groups/AI-LMM/users/taehwak.kwon/workspace/Galvatron-LM/megatron/training/chunk_markers.py
# Galvatron-LM commit a44ac0367. Used by test_chunk_markers.py for differential tests: the hidden
# regular markers of route_prev_01 (apply_variable_chunk_markers with placement 'regular' ->
# regular_positions + insert_variable_chunk_markers[_last]).
import torch


def marker_anchors(is_marker: torch.Tensor, route: str = 'own') -> torch.Tensor:
    """Router anchors ``[batch, L]`` (long): the position whose gate logits route each position.

    ``own``: the last marker at or before the position, so a marker routes itself and the tokens
    after it (it runs on the experts it chooses). ``prev``: real tokens as for ``own``, but a marker
    takes the marker before it, so a marker runs on the experts already in use and its choice first
    applies to the next token; an on-device runtime can load the new experts while it computes the
    marker. The first marker of a sample has no marker before it and takes itself; see
    ``router_anchors`` for ``--chunk-marker-first shared_only``.
    """
    b, length = is_marker.shape
    ar = torch.arange(length, device=is_marker.device).expand(b, -1)
    own = torch.cummax(torch.where(is_marker, ar, torch.zeros_like(ar)), dim=1).values
    if route == 'own':
        return own.contiguous()
    if route != 'prev':
        raise ValueError(f"chunk marker route must be 'own' or 'prev', got {route!r}")
    before = torch.cat([own[:, :1], own[:, :-1]], dim=1)  # last marker strictly before (position 0: itself)
    return torch.where(is_marker, before, own).contiguous()



def regular_positions(s: int, interval: int, max_markers: int) -> list:
    """Real-token indices with a marker in front: ``0, interval, 2 interval, ...`` below ``s``."""
    return list(range(0, s, interval))[:max_markers]


def insert_variable_chunk_markers(
    tokens: torch.Tensor,
    labels: torch.Tensor,
    loss_mask: torch.Tensor,
    inserts: list,
    *,
    marker_id: int,
    pad_id: int,
    slots: int,
    route: str = 'own',
):
    """Hidden variable markers. ``inserts[b]`` lists the real-token indices with a marker in front.

    Returns ``(tokens, labels, loss_mask, position_ids, anchors, is_marker)`` of shape
    ``[batch, S + slots]``: real token ``j`` keeps its input -> target pair (``window[j] -> window[j+1]``,
    original mask), markers and pads have loss 0, ``position_ids`` are the RoPE positions, ``anchors``
    the router anchors of ``marker_anchors(is_marker, route)``.
    """
    b, s = tokens.shape
    dev = tokens.device
    length = s + slots
    window = torch.cat([tokens[:, :1], labels], dim=1)  # [b, s + 1]
    before = torch.zeros(b, s, dtype=torch.bool, device=dev)
    for i, ins in enumerate(inserts):
        assert ins[0] == 0 and len(ins) <= slots, (len(ins), slots)
        before[i, torch.as_tensor(ins, device=dev)] = True
    pos = torch.arange(s, device=dev) + torch.cumsum(before.long(), dim=1)  # new position of real token j
    marker_pos = torch.where(before, pos - 1, torch.full_like(pos, length))  # dump slot = length
    real_idx = torch.arange(s, device=dev).expand(b, -1)

    def scatter(fill, dtype, real_vals, marker_vals):
        out = torch.full((b, length + 1), fill, dtype=dtype, device=dev)
        out.scatter_(1, pos, real_vals.to(dtype))
        out.scatter_(1, marker_pos, marker_vals.to(dtype))
        return out[:, :length].contiguous()

    new_tokens = scatter(pad_id, tokens.dtype, window[:, :s], torch.full_like(pos, marker_id))
    new_labels = scatter(pad_id, labels.dtype, window[:, 1:], torch.full_like(pos, pad_id))
    new_mask = scatter(0, loss_mask.dtype, loss_mask, torch.zeros_like(pos))
    position_ids = scatter(s, torch.long, real_idx, real_idx)  # marker before j -> position j; pads -> s
    is_marker = scatter(0, torch.bool, torch.zeros_like(before), before)
    anchors = marker_anchors(is_marker, route)
    return new_tokens, new_labels, new_mask, position_ids, anchors, is_marker


def insert_variable_chunk_markers_last(
    tokens: torch.Tensor,
    labels: torch.Tensor,
    loss_mask: torch.Tensor,
    inserts: list,
    *,
    marker_id: int,
    pad_id: int,
    slots: int,
    route: str = 'own',
):
    """Same markers as ``insert_variable_chunk_markers`` but stored after the real tokens.

    Layout ``[real token 0 .. s-1 | marker 0 .. slots-1]``: the real tokens keep their order, marker ``m``
    (in front of real token ``inserts[b][m]``) sits at ``s + m`` and has RoPE position ``inserts[b][m]``. The
    hidden-marker attention then needs no reordering (``marker_split_attention``) and ``anchors`` index the new
    layout. Up to ``slots`` markers per sample; the unused slots at the end are pads (chunk-size annealing, whose
    marker count changes every step; sentence128_docstart and sentence_staged_doc, whose count changes per
    sample): token ``pad_id``, no loss, RoPE position ``s`` (``variable_padding_mask`` finds them there), not
    markers, and anchored to the last marker (they run on that chunk's experts), as the pads of the interleaved
    layout. ``set_marker_split`` lets a pad attend to itself only.
    Returns the same 6 tensors; the number of real tokens that precede marker ``m`` is ``position_ids[:, s + m]``.
    ``route`` as in ``marker_anchors``: ``own`` (a marker routes itself) or ``prev`` (a marker takes the marker
    before it; the first one takes itself).
    """
    b, s = tokens.shape
    dev = tokens.device
    window = torch.cat([tokens[:, :1], labels], dim=1)  # [b, s + 1]
    for ins in inserts:
        assert ins[0] == 0 and len(ins) <= slots, (len(ins), slots)
    counts = torch.as_tensor([len(ins) for ins in inserts], dtype=torch.long, device=dev)  # [b] markers per sample
    # Marker positions, padded with ``s`` (the pads' RoPE position) up to ``slots``; one host-to-device copy.
    marker_before = torch.as_tensor([list(ins) + [s] * (slots - len(ins)) for ins in inserts], dtype=torch.long, device=dev)
    before = torch.zeros(b, s + 1, dtype=torch.bool, device=dev)
    before.scatter_(1, marker_before, True)
    marker_rank = torch.cumsum(before[:, :s].long(), dim=1) - 1  # last marker at or before real token j (marker 0 is at j = 0)
    new_tokens = torch.cat([window[:, :s], torch.full((b, slots), marker_id, dtype=tokens.dtype, device=dev)], dim=1)
    new_labels = torch.cat([window[:, 1:], torch.full((b, slots), pad_id, dtype=labels.dtype, device=dev)], dim=1)
    new_mask = torch.cat([loss_mask, torch.zeros((b, slots), dtype=loss_mask.dtype, device=dev)], dim=1)
    real_pos = torch.arange(s, device=dev).expand(b, -1)
    position_ids = torch.cat([real_pos, marker_before], dim=1)
    slot = torch.arange(slots, device=dev).expand(b, -1)
    is_pad = slot >= counts[:, None]
    is_marker = torch.cat([torch.zeros(b, s, dtype=torch.bool, device=dev), ~is_pad], dim=1)
    new_tokens[:, s:] = torch.where(is_pad, torch.full_like(slot, pad_id).to(tokens.dtype), new_tokens[:, s:])
    marker_idx = s + slot
    if route == 'own':
        marker_anchor = marker_idx
    elif route == 'prev':
        marker_anchor = torch.cat([marker_idx[:, :1], marker_idx[:, :-1]], dim=1)
    else:
        raise ValueError(f"chunk marker route must be 'own' or 'prev', got {route!r}")
    last_marker = s + counts[:, None] - 1  # pads keep the last marker's anchor
    marker_anchor = torch.where(is_pad, last_marker.expand_as(marker_anchor), marker_anchor)
    anchors = torch.cat([s + marker_rank, marker_anchor], dim=1)
    return new_tokens, new_labels, new_mask, position_ids, anchors, is_marker


