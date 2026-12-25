# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
"""Block-wise Expert Selection (BlES) loss, CoSMoEs (Meta Reality Labs, arXiv 2503.00245 §2.3).

A training-time auxiliary loss on a standard per-token MoE router that makes consecutive tokens
keep the same experts, so fewer experts are swapped during on-device decoding. The model
architecture and the routing rule are unchanged. For router logits ``R [T, B, E]`` of one layer:

    W      = softmax(tau * R)                                                     (Eq. 2)
    S      = top-k experts of W per token                                         (Eq. 3)
    H      = sum_{b,t,e} | [e in S[b,t+1]] - [e in S[b,t]] |                      (Eq. 4)
    H_norm = (H / 2) / (B * K * (T - 1))    fraction of expert slots replaced     (Eq. 5)
    L_norm = sum_{b,t,e} | W[b,t+1,e] - W[b,t,e] | / (B * T)                      (Eq. 6)
    loss   = H_norm * L_norm                                                      (Eq. 7)

``H_norm`` is not differentiable (a count); the gradient flows through ``L_norm`` only, scaled by
how many replacements currently happen. ``H_norm`` is also the paper's "Expert Replacement"
(ExRep) metric.

Not given in the paper, chosen here: the loss coefficient (``moe_bles_loss_coeff``), the
temperature (``moe_bles_temperature``, default 1), and how layers are combined (each MoE layer
adds ``coeff * loss``, like the load-balancing loss). The sums run over the local micro-batch.
"""

from typing import Tuple

import torch


def expert_replacement_ratio(selected: torch.Tensor) -> torch.Tensor:
    """Eq. 4-5 on a bool map ``selected [T, B, E]`` (True = expert is one of the token's top-k):
    replaced expert slots between consecutive tokens / all slots of tokens 2..T. Float64 scalar."""
    seq = selected.shape[0]
    if seq < 2:
        return torch.zeros((), dtype=torch.float64, device=selected.device)
    changes = (selected[1:] != selected[:-1]).sum().double()
    slots = selected[1:].sum().double().clamp(min=1.0)
    return changes / 2.0 / slots


def bles_loss(
    logits: torch.Tensor, topk: int, temperature: float = 1.0
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """BlES loss of one MoE layer.

    Args:
        logits: router logits ``[T, B, E]`` (sequence first, as in Megatron).
        topk: experts selected per token.
        temperature: ``tau`` of Eq. 2 (multiplies the logits).

    Returns:
        ``(loss, h_norm, l_norm)`` scalars (fp32): ``loss = h_norm * l_norm``; ``h_norm`` has no
        gradient.
    """
    seq, bsz, _ = logits.shape
    if seq < 2:
        zero = logits.float().sum() * 0.0
        return zero, zero.detach(), zero.detach()
    w = torch.softmax(logits.float() * temperature, dim=-1)
    with torch.no_grad():
        selected = torch.zeros_like(w, dtype=torch.bool).scatter_(
            -1, w.topk(topk, dim=-1).indices, True
        )
        changes = (selected[1:] != selected[:-1]).sum()
        h_norm = changes.float() / 2.0 / (bsz * topk * (seq - 1))
    l_norm = (w[1:] - w[:-1]).abs().sum() / (bsz * seq)
    return h_norm * l_norm, h_norm, l_norm.detach()
