# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
"""StickyMoE routing-consistency loss (Sticky Routing, arXiv 2607.08780, Sec. 4.1) and the
matching offline measurement (per-layer L_cons and top-1 switch rate).

This module imports only torch, so a measurement tool outside Megatron (e.g. the bench-eval
swap/DRAM tool) can import it directly or copy it.

Definitions (paper Eq. cons_loss / cons_loss_full, public code losses.py soft_consistency_loss):

    g_t       = normalized router score distribution over ALL experts of token t, from the
                RAW logits (no expert bias): softmax for softmax gating; sigmoid(l) / sum
                sigmoid(l) for sigmoid gating (same as moe_utils.compute_normalized_router_scores).
    L_cons^l  = mean over the B * (S - 1) adjacent pairs (t-1, t) INSIDE each sequence of
                sum_e (g_t[e] - g_{t-1}[e])^2.
    L_cons    = mean over the MoE layers of L_cons^l (the router attaches coeff / num_moe_layers
                per layer, so the summed per-layer terms equal coeff * L_cons).

Pairs never cross batch rows. No document-boundary (EOD) masking (paper: flat stream). A pair is
dropped only when either token is padding.

Top-1 switch rate (paper Sec. 5.5 / metrics.py switch_rate): the fraction of adjacent pairs whose
top-1 expert differs. Without ``expert_bias`` the top-1 is argmax g_t (= argmax of the raw logits;
the paper's definition). With ``expert_bias`` (QB / aux-loss-free bias in score space) the top-1 is
argmax(score_t + bias), i.e. the expert the router actually ranks first.
"""
from typing import Dict, Iterable, List, Literal, Mapping, Optional, Sequence, Union

import torch

Layout = Literal["sbe", "bse"]


def normalized_router_scores(logits: torch.Tensor, score_function: str) -> torch.Tensor:
    """Float32 normalized score distribution over all experts (last dim). Bit-identical to
    ``moe_utils.compute_normalized_router_scores`` (kept local so this module needs only torch)."""
    if score_function == "softmax":
        return torch.softmax(logits, dim=-1, dtype=torch.float32)
    if score_function == "sigmoid":
        scores = torch.sigmoid(logits.float())
    elif score_function == "sqrtsoftplus":
        scores = torch.nn.functional.softplus(logits.float()).sqrt()
    else:
        raise ValueError(f"Invalid score_function: {score_function}")
    return scores / (scores.sum(dim=-1, keepdim=True) + 1e-20)


def raw_router_scores(logits: torch.Tensor, score_function: str) -> torch.Tensor:
    """Float32 unnormalized selection scores (the space an expert bias is added in)."""
    if score_function == "softmax":
        return torch.softmax(logits, dim=-1, dtype=torch.float32)
    if score_function == "sigmoid":
        return torch.sigmoid(logits.float())
    if score_function == "sqrtsoftplus":
        return torch.nn.functional.softplus(logits.float()).sqrt()
    raise ValueError(f"Invalid score_function: {score_function}")


def count_moe_layers(moe_layer_freq: Union[None, int, Sequence[int]], num_layers: int) -> int:
    """Number of MoE layers of the main stack (same rule as training.py MoE logging)."""
    if isinstance(moe_layer_freq, str):
        raise TypeError(
            f"moe_layer_freq must be parsed to an int or a list, got the string {moe_layer_freq!r}"
        )
    if moe_layer_freq is None:
        return num_layers
    if isinstance(moe_layer_freq, int):
        return sum(1 for i in range(num_layers) if i % moe_layer_freq == 0)
    return int(sum(1 for f in moe_layer_freq if f))


def _to_sbe(x: torch.Tensor, layout: Layout) -> torch.Tensor:
    if x.dim() != 3:
        raise ValueError(f"expected a 3-D [S, B, E] / [B, S, E] tensor, got shape {tuple(x.shape)}")
    if layout == "sbe":
        return x
    if layout == "bse":
        return x.transpose(0, 1)
    raise ValueError(f"layout must be 'sbe' or 'bse', got {layout!r}")


def _valid_pairs(padding_mask: Optional[torch.Tensor], s: int, b: int, layout: Layout, device):
    """[S-1, B] bool: pair (t-1, t) is used iff neither token is padding (True = padding)."""
    if padding_mask is None:
        return None
    pm = padding_mask.to(device=device, dtype=torch.bool)
    if layout == "bse":
        pm = pm.transpose(0, 1)
    pm = pm.reshape(s, b)
    return ~(pm[1:] | pm[:-1])


def consistency_loss(
    logits: torch.Tensor,
    score_function: str = "sigmoid",
    padding_mask: Optional[torch.Tensor] = None,
    layout: Layout = "sbe",
) -> torch.Tensor:
    """Per-layer StickyMoE consistency loss L_cons^l (differentiable, fp32 scalar).

    Args:
        logits: raw router logits (no expert bias), [S, B, E] (``layout='sbe'``, Megatron's
            router layout) or [B, S, E] (``layout='bse'``). Differencing is ALWAYS along the
            sequence axis.
        score_function: 'sigmoid' (normalized sigmoid), 'softmax' or 'sqrtsoftplus'.
        padding_mask: optional bool mask, [S, B] for 'sbe' / [B, S] for 'bse' (or the same
            number of elements flattened in that order); True = padding.
        layout: see ``logits``.

    Returns:
        mean over valid adjacent pairs of ||g_t - g_{t-1}||^2 (0 when there is no valid pair).
    """
    x = _to_sbe(logits, layout)
    s, b, _ = x.shape
    g = normalized_router_scores(x, score_function)
    d = (g[1:] - g[:-1]).pow(2).sum(dim=-1)  # [S-1, B]
    valid = _valid_pairs(padding_mask, s, b, layout, d.device)
    if valid is None:
        if d.numel() == 0:
            return d.sum()
        return d.mean()
    return (d * valid).sum() / valid.sum().clamp(min=1)


def consistency_stats(
    logits: torch.Tensor,
    score_function: str = "sigmoid",
    padding_mask: Optional[torch.Tensor] = None,
    layout: Layout = "sbe",
    expert_bias: Optional[torch.Tensor] = None,
) -> Dict[str, float]:
    """Additive (no-grad) statistics of one layer's logits, so batches can be summed.

    Returns dict with ``cons_sum`` (sum of ||g_t - g_{t-1}||^2 over valid pairs),
    ``switch_sum`` (number of valid pairs whose top-1 expert differs) and ``num_pairs``.
    See the module docstring for the top-1 definition with / without ``expert_bias``.
    """
    with torch.no_grad():
        x = _to_sbe(logits, layout)
        s, b, _ = x.shape
        g = normalized_router_scores(x, score_function)
        d = (g[1:] - g[:-1]).pow(2).sum(dim=-1)
        if expert_bias is None:
            top1 = x.float().argmax(dim=-1)  # argmax g == argmax logits (monotone score fns)
        else:
            sel = raw_router_scores(x, score_function) + expert_bias.to(x.device).float()
            top1 = sel.argmax(dim=-1)
        sw = (top1[1:] != top1[:-1]).float()
        valid = _valid_pairs(padding_mask, s, b, layout, d.device)
        if valid is None:
            valid = torch.ones_like(d, dtype=torch.bool)
        v = valid.float()
        return {
            "cons_sum": float((d * v).sum()),
            "switch_sum": float((sw * v).sum()),
            "num_pairs": int(valid.sum()),
        }


def per_layer_consistency(
    logits_per_layer: Union[Sequence[torch.Tensor], Mapping[int, torch.Tensor]],
    score_function: str = "sigmoid",
    padding_mask: Optional[torch.Tensor] = None,
    layout: Layout = "sbe",
    expert_bias_per_layer: Optional[
        Union[Sequence[Optional[torch.Tensor]], Mapping[int, Optional[torch.Tensor]]]
    ] = None,
) -> List[Dict[str, float]]:
    """Offline helper (no training): per-layer L_cons and top-1 switch rate.

    Args:
        logits_per_layer: raw router logits per MoE layer (list, or {layer_number: tensor}),
            each [S, B, E] / [B, S, E] per ``layout``.
        expert_bias_per_layer: optional per-layer score-space bias (same keys/order); used only
            for the switch rate (see module docstring).

    Returns:
        one dict per layer (in the given order, or sorted by key for a mapping):
        ``layer`` (index or key), ``l_cons``, ``switch_rate``, ``num_pairs``, plus the additive
        ``cons_sum`` / ``switch_sum`` for aggregating over many batches. The model-level L_cons of
        the paper is the mean of ``l_cons`` over layers.
    """
    if isinstance(logits_per_layer, Mapping):
        keys: Iterable = sorted(logits_per_layer)
        get = logits_per_layer.__getitem__
    else:
        keys = range(len(logits_per_layer))
        get = logits_per_layer.__getitem__
    out = []
    for k in keys:
        bias = None
        if expert_bias_per_layer is not None:
            bias = expert_bias_per_layer[k]
        st = consistency_stats(get(k), score_function, padding_mask, layout, bias)
        n = max(st["num_pairs"], 1)
        out.append(
            {
                "layer": k,
                "l_cons": st["cons_sum"] / n,
                "switch_rate": st["switch_sum"] / n,
                **st,
            }
        )
    return out
