# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
"""Stepped MoE (arXiv 2610.07348 §2.3-2.4): SoftTopK, the mask generator and the per-layer router.

A mask generator (one linear layer, ``hidden -> num_moe_layers * num_experts``) reads the output of
the dense layers at the FIRST token of every segment of ``moe_stepped_segment_size`` tokens and
decides the expert masks of ALL following MoE layers at once (``[S/seg, B, L_moe, E]`` logits).
Segment ``s`` covers tokens ``[seg*s, seg*s + seg - 1]``; every token of it is at a position
``>= seg*s``, so the routing is causal.

Masks: SoftTopK (CoDA) scores λ (Σλ = k) with ε = eps_rel * std(logits) (detached), the selection
is the top-k indices of λ (one place), the routed experts are summed WITHOUT routing weights
(probs are exactly 1.0 in forward, straight-through gradient of λ in backward) plus the shared
experts. Balancing: global aux loss with P_i from λ/k and f_i from the selection, z-loss on the
generator logits of each layer; or (``quantile_balancing``, global batch, our change to the paper,
which has no balancing) a per-layer K3 bias on the SELECTION only: top-k of
``sigmoid(logits) + bias`` (``stepped_qb_select``), while λ (the gradient path) stays unbiased.

The generator runs inside ``TransformerBlock.forward`` after the last dense layer and hands the
routing of the micro-batch to the MoE layers through a module-level stash (PP = 1, no activation
recompute of the MoE layers, no CUDA graphs: checked in ``TransformerConfig``).
"""

import math
from dataclasses import dataclass
from typing import Optional

import torch
import torch.nn.functional as F


def _soft_topk_iterative(s, k, n_iter, eps, eps0, beta):
    """CoDA Eq. (11) iterations with ε-scaling (Appendix C.2), fp32, log-space. Autograd flows through."""
    log_k = math.log(k)
    b = torch.zeros_like(s)
    e = eps0
    for _ in range(n_iter):
        e = max(beta * e, eps)
        a = e * (log_k - torch.logsumexp((s + b) / e, dim=-1, keepdim=True))
        b = torch.clamp(-s - a, max=0.0)
    # One more a-update with the final b (half-step of Eq. 11) so that Σλ = k.
    a = e * (log_k - torch.logsumexp((s + b) / e, dim=-1, keepdim=True))
    return torch.exp((s + b + a) / e)


def _soft_topk_exact(s, k, eps, n_bisect=40):
    """Exact solution of CoDA Eq. (10): λ = min(1, exp((s + a)/ε)), scalar a with Σλ = k.

    This is the fixed point that the Eq. (11) updates converge to (b = min(-s - a, 0) ⇒
    exp((s+a+b)/ε) = min(1, exp((s+a)/ε))). Solved by bisection on a (Σλ is monotone in a), then a
    value-neutral Newton step so that autograd yields the implicit-function gradient dλ/ds of the exact solution.
    """
    n = s.shape[-1]
    with torch.no_grad():
        kth = s.topk(k, dim=-1).values[..., -1:]  # a_hi: top-k saturate => Σλ >= k
        hi = -kth
        lo = -s.amax(-1, keepdim=True) + eps * math.log(k / n)  # Σλ <= k
        for _ in range(n_bisect):
            mid = 0.5 * (lo + hi)
            tot = torch.exp(torch.clamp((s + mid) / eps, max=0.0)).sum(-1, keepdim=True)
            big = tot > k
            hi = torch.where(big, mid, hi)
            lo = torch.where(big, lo, mid)
        a0 = 0.5 * (lo + hi)
    u = (s + a0) / eps
    lam0 = torch.exp(torch.clamp(u, max=0.0))
    # d Σλ / d a (detached): unsaturated entries contribute λ/ε
    g_a = (lam0 * (u < 0)).sum(-1, keepdim=True).detach() / eps
    g_a = g_a.clamp_min(1e-3)  # plateau rows (top-k saturated, gap >> ε): gradient ≈ 0 anyway
    # Value-neutral Newton step: a = a0 - (g(s, a0) - g(s, a0).detach()) / g_a. Value is a0; autograd gives
    # da/ds = -(∂g/∂s)/(∂g/∂a), the implicit-function gradient of the exact solution.
    g = torch.exp(torch.clamp((s + a0) / eps, max=0.0)).sum(-1, keepdim=True)
    a = a0 - (g - g.detach()) / g_a
    return torch.exp(torch.clamp((s + a) / eps, max=0.0))


def soft_topk(
    logits: torch.Tensor,
    k: int,
    n_iter: int = 20,
    eps: float = 0.03,
    eps0: float = 4.0,
    beta: float = 0.7,
    exact: bool = True,
) -> torch.Tensor:
    """Soft top-k over the last dim (CoDA, Lei et al. 2023, arXiv 2304.04947).

    Problem, Eq. (10): ``λ = argmax s^T λ + ε H(λ)  s.t.  1^T λ = k, λ ∈ [0,1]^n``,
    ``H(λ) = Σ -λ_i log λ_i``. Solution form ``λ = exp((s + b + a)/ε)``; the paper obtains (a, b) with the
    Eq. (11) updates (a' = ε ln k - ε ln Σ exp((s+b)/ε); b' = min(-s - a', 0)), T=20 iterations with the
    ε-scaling heuristic of Appendix C.2 (ε_0=4, β=0.7, ε=0.03).

    ``exact=False`` runs exactly that (paper-literal; autograd through the iterations). It does NOT meet
    Σλ=k / λ≤1 at T=20, ε=0.03 for well-separated logits (coordinate descent converges slowly). Default
    ``exact=True`` solves the same problem (10) to convergence (λ = min(1, exp((s+a)/ε)); bisection +
    implicit-gradient Newton step); ``n_iter``/``eps0``/``beta`` are then unused.

    All math in fp32 (log-space/clamped exponents; stable for |logits| ~ 50 at ε=0.03).

    Args:
        logits: [..., E] (any float dtype; upcast to fp32).
        k: sum of the output over the last dim.
    Returns:
        fp32 [..., E], values in [0, 1], Σ = k.
    """
    s = logits.float()
    assert 0 < k <= s.shape[-1], f"k={k} must be in (0, {s.shape[-1]}]"
    if exact:
        return _soft_topk_exact(s, k, eps)
    return _soft_topk_iterative(s, k, n_iter, eps, eps0, beta)


def hard_mask_st(lam: torch.Tensor, k: int) -> torch.Tensor:
    """Straight-through hard mask: forward = exact top-k 0/1 of ``lam``, backward = grad of ``lam``.

    Ties are broken deterministically by ``torch.topk`` (exactly k ones per row).
    """
    idx = lam.detach().topk(k, dim=-1, sorted=True).indices
    hard = torch.zeros_like(lam).scatter_(-1, idx, 1.0)
    return hard + lam - lam.detach()


# ---------------------------------------------------------------------------------------------
# Mask generator and the routing of one micro-batch
# ---------------------------------------------------------------------------------------------
class SteppedMaskGenerator(torch.nn.Module):
    """Linear ``hidden -> num_moe_layers * num_experts`` (no bias) on the first token of every
    segment: ``[S, B, H] -> [S/seg, B, L_moe, E]`` fp32 logits.

    The weight is a router-like parameter and gets the routers' treatment: fp32 at creation,
    ``init_method``, stored in ``params_dtype``, fp32 compute, and ``use_muon = False`` when the
    routers skip Muon (``moe_router_skip_muon``).
    """

    def __init__(
        self,
        hidden: int,
        num_moe_layers: int,
        num_experts: int,
        segment_size: int = 16,
        init_method=None,
        params_dtype: torch.dtype = torch.float32,
        skip_muon: bool = False,
    ):
        super().__init__()
        self.hidden = hidden
        self.num_moe_layers = num_moe_layers
        self.num_experts = num_experts
        self.segment_size = segment_size
        self.weight = torch.nn.Parameter(
            torch.empty((num_moe_layers * num_experts, hidden), dtype=torch.float32)
        )
        if init_method is not None:
            init_method(self.weight)
        else:
            torch.nn.init.normal_(self.weight, std=hidden**-0.5)
        self.weight.data = self.weight.data.to(dtype=params_dtype)
        setattr(self.weight, 'sequence_parallel', False)
        if skip_muon:
            setattr(self.weight, 'use_muon', False)
        else:
            # Same MuonH treatment as the per-layer routers: Newton-Schulz and hyperball radius per
            # [num_experts, hidden] block (one block = one MoE layer's gate), not on the whole
            # [L_moe * E, hidden] matrix (that would couple the layers' updates and let the norm
            # migrate between them).
            setattr(self.weight, 'hyperball_head_split', (0, num_experts))

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """``hidden_states [S, B, H]`` -> fp32 logits ``[S/seg, B, L_moe, E]`` from rows
        ``0, seg, 2*seg, ...`` (the first token of each segment)."""
        assert hidden_states.dim() == 3, f"need [S, B, H], got {tuple(hidden_states.shape)}"
        S, B, _ = hidden_states.shape
        if S % self.segment_size != 0:
            raise ValueError(
                f"sequence length {S} is not a multiple of the Stepped segment {self.segment_size}"
            )
        first = hidden_states[:: self.segment_size]
        logits = F.linear(first.float(), self.weight.float())
        return logits.view(S // self.segment_size, B, self.num_moe_layers, self.num_experts)


@dataclass
class SteppedRouting:
    """Routing of one micro-batch for all MoE layers (segment rows ``[Ns, B, L_moe, ...]``).

    ``logits`` fp32 (with grad), ``lam`` SoftTopK scores (with grad, Σ = k), ``idx`` the top-k
    indices of ``lam`` (THE selection), ``eps`` the ε used (0-d, detached), ``segment_size``.
    """

    logits: torch.Tensor
    lam: torch.Tensor
    idx: torch.Tensor
    eps: torch.Tensor
    segment_size: int


def stepped_eps(logits: torch.Tensor, eps_rel: float, floor: float = 1e-4) -> torch.Tensor:
    """ε = eps_rel * std(logits) over the whole call (all segments, layers, experts), detached,
    floored at ``floor``. 0-d tensor on the logits' device (no host sync)."""
    return (logits.detach().float().std() * eps_rel).clamp_min(floor)


def compute_stepped_routing(
    logits: torch.Tensor, k: int, eps_rel: float, segment_size: int
) -> SteppedRouting:
    """SoftTopK of the generator logits ``[Ns, B, L, E]`` (one call for all layers) and the
    selection = top-k indices of λ."""
    eps = stepped_eps(logits, eps_rel)
    lam = soft_topk(logits, k, eps=eps)
    idx = lam.detach().topk(k, dim=-1, sorted=True).indices
    return SteppedRouting(logits=logits, lam=lam, idx=idx, eps=eps, segment_size=segment_size)


def stepped_frozen_frac(lam: torch.Tensor, k: int, thresh: float = 1e-3) -> torch.Tensor:
    """Fraction of rows (segment, layer) whose (k+1)-th largest λ is below ``thresh`` (rows that
    are effectively hard: ~no gradient reaches the generator). 0-d, detached."""
    lam = lam.detach()
    if k >= lam.shape[-1]:
        return torch.zeros((), device=lam.device)
    kth1 = lam.topk(k + 1, dim=-1).values[..., k]
    return (kth1 < thresh).float().mean()


def _expand_segments(x: torch.Tensor, segment_size: int) -> torch.Tensor:
    """``[Ns, B, ...]`` -> token rows ``[Ns*seg*B, ...]`` in the router's row order
    (row = s*B + b for token s = n*seg + i)."""
    ns, b = x.shape[:2]
    rest = x.shape[2:]
    return x.unsqueeze(1).expand(ns, segment_size, b, *rest).reshape(ns * segment_size * b, *rest)


def stepped_layer_route(
    routing: SteppedRouting,
    layer: int,
    num_experts: int,
    routed_scale: float = 1.0,
    idx: Optional[torch.Tensor] = None,
):
    """Token-level routing of MoE layer ``layer`` (0-based among the MoE layers).

    ``routed_scale`` (``moe_stepped_routed_scale``) is a constant multiplier on the routed expert
    sum: probs are ``routed_scale`` (forward) on the selected experts. 1.0 = paper.
    ``idx`` (``[Ns, B, k]``) replaces the selection (top-k of λ) of this layer; the Quantile
    Balancing selection (``stepped_qb_select``) passes its biased top-k here. λ (the gradient
    path) is unchanged.

    Returns ``(probs [N, E] fp32, routing_map [N, E] bool, lam_tok [N, E], logits_seg [Ns*B, E])``
    with ``N = S * B``. ``routing_map`` comes from the top-k indices of λ (or ``idx``) only.
    ``probs`` is ``hard + (λ - λ.detach())``: forward exactly 1.0 on the selected experts and exactly 0.0
    elsewhere (the parentheses matter: ``(hard + λ) - λ`` gives 0.99999994), backward = grad of λ
    (straight-through)."""
    seg = routing.segment_size
    lam = routing.lam[:, :, layer]  # [Ns, B, E]
    if idx is None:
        idx = routing.idx[:, :, layer]  # [Ns, B, k]
    hard = torch.zeros(lam.shape, dtype=torch.bool, device=lam.device).scatter_(-1, idx, True)
    probs_seg = hard.to(lam.dtype) + (lam - lam.detach())
    if routed_scale != 1.0:
        probs_seg = probs_seg * routed_scale
    probs = _expand_segments(probs_seg, seg)
    routing_map = _expand_segments(hard, seg)
    lam_tok = _expand_segments(lam, seg)
    logits_seg = routing.logits[:, :, layer].reshape(-1, num_experts)
    return probs, routing_map, lam_tok, logits_seg


def stepped_qb_select(
    logits_seg: torch.Tensor,
    k: int,
    expert_bias: torch.Tensor,
    qb_histogram: Optional[torch.Tensor] = None,
    qb_bin_bounds: Optional[torch.Tensor] = None,
    qb_count_mask: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Quantile Balancing (Kimi K3, global batch) selection of one Stepped layer.

    Selection = top-k of ``sigmoid(logits) + expert_bias`` per segment row (``logits_seg
    [Ns*B, E]``, the generator logits of this layer), the same score space and K3 margin
    histogram as the token router (``topk_routing_with_score_function``, unfused). With zero bias
    it equals the top-k of λ (sigmoid and SoftTopK are both monotone in the logits). The bias only
    moves the selection: λ, the straight-through gradient, stays the unbiased SoftTopK of the
    logits. The histogram counts one margin sample per (segment row, expert) — the routing
    decision; every segment covers ``segment_size`` tokens, so this is the token-weighted
    quantile. ``qb_count_mask`` (bool ``[Ns*B]``) leaves rows out of the histogram.

    Returns the selected indices ``[Ns*B, k]`` (int64, no grad).
    """
    from megatron.core.transformer.moe.moe_utils import topk_routing_with_score_function

    accumulate = qb_histogram is not None
    with torch.no_grad():
        _, idx = topk_routing_with_score_function(
            logits_seg.detach().float(),
            k,
            score_function="sigmoid",
            expert_bias=expert_bias,
            dense_output=True,
            qb_histogram=qb_histogram,
            qb_bin_bounds=qb_bin_bounds if accumulate else None,
            allow_batch_invariant_sigmoid_topk=False,
            qb_count_mask=qb_count_mask if accumulate else None,
        )
    return idx.long()


# Routing of the micro-batch being run. Set by TransformerBlock.forward (cleared at its start,
# set after the last dense layer) and read by every SteppedRouter of the same forward. PP = 1.
_STEPPED_ROUTING: Optional[SteppedRouting] = None


def set_stepped_routing(routing: Optional[SteppedRouting]) -> None:
    global _STEPPED_ROUTING
    _STEPPED_ROUTING = routing


def get_stepped_routing() -> Optional[SteppedRouting]:
    return _STEPPED_ROUTING


# ---------------------------------------------------------------------------------------------
# TensorBoard statistics: stepped/logit_std, stepped/eps, stepped/frozen_frac
# ---------------------------------------------------------------------------------------------
class SteppedStatsTracker:
    """Means over the micro-batches of a step (and over all ranks at report time) of the
    generator's logit std, ε and frozen-row fraction. Detached device scalars, no host sync
    until ``report``."""

    NAMES = ("stepped/logit_std", "stepped/eps", "stepped/frozen_frac")

    def __init__(self):
        self._sums: Optional[torch.Tensor] = None
        self._count = 0

    def record(self, logit_std: torch.Tensor, eps: torch.Tensor, frozen_frac: torch.Tensor):
        vals = torch.stack([logit_std.detach().float(), eps.detach().float(),
                            frozen_frac.detach().float()])
        self._sums = vals if self._sums is None else self._sums + vals
        self._count += 1

    def report(self, iteration: int, writer=None, wandb_writer=None) -> str:
        """All-reduce (mean over ranks), log, clear. Collective: every rank must call it."""
        if self._sums is None:
            return ""
        vals = self._sums / self._count
        if torch.distributed.is_available() and torch.distributed.is_initialized():
            torch.distributed.all_reduce(vals)
            vals = vals / torch.distributed.get_world_size()
        values = vals.tolist()
        self.clear()
        for name, value in zip(self.NAMES, values):
            if writer is not None:
                writer.add_scalar(name, value, iteration)
            if wandb_writer is not None:
                wandb_writer.log({name: value}, iteration)
        return (
            f" stepped logit_std: {values[0]:.3f} | eps: {values[1]:.4f} |"
            f" frozen_frac: {values[2]:.3f} |"
        )

    def clear(self) -> None:
        self._sums = None
        self._count = 0


_STEPPED_STATS: Optional[SteppedStatsTracker] = None


def get_stepped_stats_tracker() -> SteppedStatsTracker:
    global _STEPPED_STATS
    if _STEPPED_STATS is None:
        _STEPPED_STATS = SteppedStatsTracker()
    return _STEPPED_STATS


# ---------------------------------------------------------------------------------------------
# Per-layer router
# ---------------------------------------------------------------------------------------------
from megatron.core.inference.utils import InferenceMode  # noqa: E402
from megatron.core.transformer.moe.moe_logging import get_moe_metrics_tracker  # noqa: E402
from megatron.core.transformer.moe.moe_utils import (  # noqa: E402
    MoEAuxLossAutoScaler,
    first_moe_layer_number,
    z_loss_func,
)
from megatron.core.transformer.moe.router import TopKRouter  # noqa: E402


class SteppedRouter(TopKRouter):
    """Router of one Stepped MoE layer: reads its slice of the generator's routing
    (``get_stepped_routing``) instead of computing logits. It has NO gate weight (the generator
    holds all the routing parameters).

    ``forward`` returns ``probs`` exactly 1.0 / 0.0 (routing weights are not used; straight-through
    gradient of λ) and the bool ``routing_map`` of the top-k indices of λ (with
    ``quantile_balancing``: of ``sigmoid(logits) + expert_bias``, ``stepped_qb_select``; the K3
    histogram and ``expert_bias`` update are the ``TopKRouter`` buffers). Training statistics:
    global aux loss with P_i from λ/k and f_i from ``routing_map`` (token rows, the same counting
    as the other routed runs), z-loss on this layer's generator logits (segment rows), and the
    first-MoE-layer expert-load metric.
    """

    def __init__(self, config, pg_collection=None, is_mtp_layer: bool = False,
                 hash_moe_layer_threshold: Optional[int] = None) -> None:
        super().__init__(
            config=config,
            pg_collection=pg_collection,
            is_mtp_layer=is_mtp_layer,
            hash_moe_layer_threshold=hash_moe_layer_threshold,
        )
        # The generator replaces the per-layer gates: drop the gate parameters.
        del self.weight
        self.weight = None
        if self.bias is not None:
            del self.bias
            self.bias = None
        if self.tp_group.size() > 1 or self.cp_group.size() > 1:
            raise ValueError("Stepped routing supports only TP = 1 and CP = 1 process groups.")
        self.first_moe_layer = first_moe_layer_number(config.moe_layer_freq, config.num_layers)

    def reset_parameters(self):
        if getattr(self, 'weight', None) is not None:
            super().reset_parameters()

    def gating(self, input: torch.Tensor):
        raise RuntimeError("SteppedRouter has no gate: the logits come from SteppedMaskGenerator")

    def _apply_stepped_z_loss(self, probs, logits_seg, padding_seg):
        """z-loss on this layer's generator logits (mean over segment rows), attached to probs
        (λ is computed from the un-hooked logits, so the hook must sit on a tensor that reaches the
        loss)."""
        if self.config.moe_z_loss_coeff is None or self.config.moe_z_loss_coeff == 0:
            return probs
        coeff = self.config.moe_z_loss_coeff / self.tp_cp_group.size()
        z_loss = z_loss_func(logits_seg, coeff, padding_mask=padding_seg)
        probs = MoEAuxLossAutoScaler.apply(probs, z_loss)
        get_moe_metrics_tracker().record(
            "z_loss",
            z_loss.detach() / coeff,
            self._get_metric_layer_number(),
            self.config.num_layers,
            avg_group=self.tp_dp_cp_group,
        )
        return probs

    def _qb_select(self, routing: SteppedRouting, layer: int, pad_seg: Optional[torch.Tensor]):
        """Global-batch QB selection ``[Ns, B, k]`` of this layer (``stepped_qb_select``) with this
        router's ``expert_bias``; the K3 histogram accumulates only in a training forward with
        grad (the same gate as ``TopKRouter.quantile_balancing``), and padding segments are left
        out of it."""
        ns, b = routing.logits.shape[:2]
        accumulate = (
            self.training and torch.is_grad_enabled() and not self.frozen_expert_bias
        )
        self._maintain_float32_expert_bias()
        idx = stepped_qb_select(
            routing.logits[:, :, layer].reshape(ns * b, -1),
            self.topk,
            self.expert_bias,
            qb_histogram=self.qb_histogram if accumulate else None,
            qb_bin_bounds=self.qb_bin_bounds if accumulate else None,
            qb_count_mask=None if pad_seg is None else ~pad_seg,
        )
        return idx.view(ns, b, self.topk)

    def forward(
        self,
        input: torch.Tensor,
        padding_mask: Optional[torch.Tensor] = None,
        input_ids: Optional[torch.Tensor] = None,
        packed_seq_params=None,
    ):
        """Route ``input [S, B, H]`` with the generator's masks for this layer.

        Returns ``(probs, routing_map)``, both ``[S * B, num_experts]``.
        """
        if InferenceMode.is_active():
            raise RuntimeError("Stepped routing has no inference (KV-cache) path.")
        if packed_seq_params is not None:
            raise ValueError("Stepped routing does not support packed (THD) input.")
        assert input.dim() == 3, f"Stepped routing needs [S, B, H] input, got {tuple(input.shape)}"
        seq_length, bsz = input.shape[:2]
        routing = get_stepped_routing()
        if routing is None:
            raise RuntimeError(
                "no Stepped routing for this forward (TransformerBlock sets it after the last "
                "dense layer)"
            )
        ns, rb = routing.lam.shape[:2]
        if ns * routing.segment_size != seq_length or rb != bsz:
            raise RuntimeError(
                f"Stepped routing for {ns}x{routing.segment_size} tokens x {rb} does not match the "
                f"router input {seq_length} x {bsz}"
            )
        layer = self.layer_number - self.first_moe_layer
        assert 0 <= layer < routing.lam.shape[2], (self.layer_number, self.first_moe_layer)
        pad_seg = (
            None
            if padding_mask is None
            else padding_mask[:: routing.segment_size].reshape(-1).bool()
        )
        idx = None
        if self.routing_type == "quantile_balancing":
            idx = self._qb_select(routing, layer, pad_seg)
        probs, routing_map, lam_tok, logits_seg = stepped_layer_route(
            routing, layer, self.config.num_moe_experts, self.config.moe_stepped_routed_scale,
            idx=idx,
        )

        pad = None if padding_mask is None else padding_mask.reshape(-1).bool()
        self.record_expert_load(routing_map, pad)

        if self.training and torch.is_grad_enabled():
            probs = self._apply_stepped_z_loss(probs, logits_seg, pad_seg)
            if self.get_aux_loss_coeff("global_aux_loss") > 0:
                scores = lam_tok / self.topk  # P_i from λ/k (rows sum to 1)
                map_for_aux = routing_map
                if pad is not None:
                    scores = scores.masked_fill(pad[:, None], 0.0)
                    map_for_aux = routing_map & ~pad[:, None]
                probs = self._apply_global_aux_loss(
                    probs, scores, map_for_aux, with_padding_mask=pad is not None
                )
        return probs, routing_map
