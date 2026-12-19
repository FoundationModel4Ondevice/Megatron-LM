# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Regular ``<chunk>`` markers (ported from Galvatron-LM ``megatron/training/chunk_markers.py``).

Training-data transform applied in ``forward_step`` after the batch is fetched
(``--chunk-marker-interval N``; off by default). The dataset keeps building windows of
``--seq-length`` (``S``) real tokens; the transform puts a marker token in front of every ``N``
real tokens:

    <chunk> t[0] ... t[N-1] <chunk> t[N] ... t[2N-1] ... <chunk> t[S-N] ... t[S-1]

so the model runs on ``S + S / N`` positions and no real token is dropped (the dataset, token
accounting and ``max_seq_length_per_sample`` stay at ``S``: only the model tensors are longer). This is the layout of Galvatron's hidden markers (``insert_variable_chunk_markers`` with
the regular placement, the path route_prev_01 took):

* every real token keeps its own input -> target pair: ``tokens[j] -> labels[j]`` with the loss
  mask ``loss_mask[j]`` it had without markers (EOD masking included). A real token right before a
  marker still predicts the next *real* token, so the markers are never prediction targets and
  ``loss_mask.sum()`` (the token count the loss is normalised by) is the same as without markers;
* a marker row gets loss mask 0 (its label is a placeholder: the next real token);
* RoPE positions (``--rope-from-position-ids``): real token ``j`` keeps its position without
  markers (``position_ids[:, j]``, i.e. ``j``), a marker takes the position of the real token right
  after it, so distances between real tokens are the same as without markers.

Hiding the markers in attention is ``megatron/core/transformer/marker_attention.py``
(``--chunk-marker-hide``); routing by the markers is a separate step.
Not supported with packed sequences / THD, attention masks built in the dataloader, TP > 1,
CP > 1 or PP > 1 (checked in ``validate_args`` and at the call site).
"""

from __future__ import annotations

from typing import Tuple

import torch


def marked_seq_length(data_seq_length: int, interval: int) -> int:
    """Model sequence length for ``data_seq_length`` real tokens with a marker every ``interval``."""
    if interval <= 0:
        return data_seq_length
    if data_seq_length % interval != 0:
        raise ValueError(
            f"--chunk-marker-interval ({interval}) must divide the data sequence length "
            f"({data_seq_length})"
        )
    return data_seq_length + data_seq_length // interval


def insert_regular_chunk_markers(
    tokens: torch.Tensor,
    labels: torch.Tensor,
    loss_mask: torch.Tensor,
    position_ids: torch.Tensor,
    interval: int,
    marker_id: int,
    *,
    move_last: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Insert a marker in front of every ``interval`` real tokens of ``[B, S]`` tensors.

    Returns ``(tokens, labels, loss_mask, position_ids, is_marker)``, each ``[B, S + S / interval]``.

    Default layout (Galvatron interleaved): position ``c * (interval + 1)`` is the marker of chunk
    ``c`` and positions ``c * (interval + 1) + 1 + i`` hold real token ``c * interval + i``.
    ``move_last=True`` stores the same markers after the real tokens (``[real 0..S-1 | marker
    0..S/interval-1]``, Galvatron ``--chunk-marker-move-last``); values per token are the same.

    Real rows keep ``tokens / labels / loss_mask / position_ids`` of the input; marker rows get
    ``marker_id``, the label of a placeholder (the next real token, masked), loss mask 0 and the
    position id of the real token after them.
    """
    if tokens.dim() != 2:
        raise ValueError(f"expected [batch, seq] tokens, got shape {tuple(tokens.shape)}")
    for name, t in (("labels", labels), ("loss_mask", loss_mask), ("position_ids", position_ids)):
        if t.shape != tokens.shape:
            raise ValueError(f"{name} shape {tuple(t.shape)} != tokens shape {tuple(tokens.shape)}")
    b, s = tokens.shape
    n = interval
    length = marked_seq_length(s, n)  # validates interval | s
    m = s // n
    dev = tokens.device

    # The real token each marker precedes: 0, N, 2N, ...
    first_of_chunk = torch.arange(0, s, n, device=dev)  # [m]
    marker_tokens = torch.full((b, m), marker_id, dtype=tokens.dtype, device=dev)
    marker_labels = tokens[:, first_of_chunk].to(labels.dtype)  # placeholder, masked
    marker_mask = torch.zeros((b, m), dtype=loss_mask.dtype, device=dev)
    marker_pos = position_ids[:, first_of_chunk]

    if move_last:
        new_tokens = torch.cat([tokens, marker_tokens], dim=1)
        new_labels = torch.cat([labels, marker_labels], dim=1)
        new_mask = torch.cat([loss_mask, marker_mask], dim=1)
        new_pos = torch.cat([position_ids, marker_pos], dim=1)
        is_marker = torch.zeros((b, length), dtype=torch.bool, device=dev)
        is_marker[:, s:] = True
    else:

        def interleave(markers: torch.Tensor, real: torch.Tensor) -> torch.Tensor:
            return torch.cat([markers.view(b, m, 1), real.view(b, m, n)], dim=2).reshape(b, length)

        new_tokens = interleave(marker_tokens, tokens)
        new_labels = interleave(marker_labels, labels)
        new_mask = interleave(marker_mask, loss_mask)
        new_pos = interleave(marker_pos, position_ids)
        is_marker = torch.zeros((b, m, n + 1), dtype=torch.bool, device=dev)
        is_marker[:, :, 0] = True
        is_marker = is_marker.view(b, length)
    return (
        new_tokens.contiguous(),
        new_labels.contiguous(),
        new_mask.contiguous(),
        new_pos.contiguous(),
        is_marker,
    )


def strip_chunk_markers(x: torch.Tensor, is_marker: torch.Tensor) -> torch.Tensor:
    """Drop the marker rows of ``[B, L]`` ``x`` (every sample has the same number of markers)."""
    b = x.shape[0]
    return x[~is_marker].view(b, -1)
