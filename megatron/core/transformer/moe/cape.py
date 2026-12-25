# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
"""CAPE-MoE (arXiv 2612.24005 §3.1-3.2): a per-segment expert pool, token-level top-k inside it.

The MoE layers (all after the dense prefix) are split into ``moe_cape_num_stages`` equal stages.
Each stage has one router that reads the hidden state at the stage boundary (the output of the
last layer before the stage) at EVERY token:

    front end: RMSNorm -> Linear(hidden -> moe_cape_router_hidden) -> SiLU      (one per stage)
    heads    : Linear(moe_cape_router_hidden -> num_experts), one per MoE layer of the stage

giving logits ``z[l, t]`` over all experts, ``p[l, t] = softmax(z[l, t])``.

Pool (per layer ``l``, per segment ``c`` of ``S = moe_cape_segment_size`` tokens, ``P =
moe_cape_pool_size`` experts), from the segment's first token ("anchor" ``a_c``):

    K = moe_cape_anchor_topk slots : top-K of p[l, a_c]
    P - K slots                    : top of r[l, c] outside those K, with            (Eq. 1)
        r[l, c] = (1 - λ) p[l, a_c] + λ mean_{t in segment c-1} p[l, t],  λ = moe_cape_history_weight
    first segment of a sample      : top-P of p[l, a_c] (no history)

The pool uses only positions <= the anchor, so it is causal and fixed for the whole segment.

Token routing (Eq. 2): every token takes the top-k logits INSIDE its segment's pool and the
weights are the softmax over those k raw logits (the stock ``TopKRouter`` path with the logits
outside the pool masked), plus the always-on shared expert.

What the paper does not state and this file assumes: the pool choice is not differentiated (it
is computed from detached probabilities; the router is trained through the softmax of Eq. 2 and
the balance losses); bias-free projections; fp32 routing math.

Not implemented (paper §3.3): the SwiftKV SingleInputKV boundary of the second stage (an
inference-cost feature; every layer here keeps its own K/V), sigmoid-gated shared experts, and
the SFT / decode-time pool rules (last prompt token as anchor). There is no KV-cache inference
path.

Balancing follows the other routed runs of this repo (the paper states no balancing device), one
of two modes chosen by ``moe_router_load_balancing_type``:

* ``global_aux_loss`` (softmax gating, as above): the z-loss is taken on the full (unmasked)
  logits, the global aux loss on the pool-restricted distribution that actually selects the
  experts.
* ``quantile_balancing`` (global batch, Kimi K3; the recipe of ``token_qb`` and of the other
  routed presets): sigmoid gating. Scores ``s = sigmoid(z)``; each MoE layer has a K3 bias ``b``
  (the ``expert_bias`` buffer of its ``CapeRouter``) that is added to BOTH selections and to
  nothing else:

      pool  : top-K of ``s[a_c] + b``, then top-(P-K) of ``r + b`` outside them, with
              ``r = (1 - λ) s[a_c] + λ mean_{segment c-1} s``   (Eq. 1 on sigmoid scores)
      token : top-k of ``s[t] + b`` inside the pool; weights = the selected ``s[t]`` normalized
              to sum 1 (the stock sigmoid routing; no bias in the weights)

  The bias has to act on the pool: an expert that is in no pool cannot be loaded by any token
  bias. K3 margin of (token t, expert e) = the bias e would need to be selected at t under both
  rules, ``max(token_cut[t] - s[t, e], min(anchor_cut - s[a_c, e], rest_cut - r[c, e]))`` with
  ``token_cut`` the (k+1)-th biased score inside the pool, ``anchor_cut`` the (K+1)-th biased
  anchor score and ``rest_cut`` the best biased ``r`` outside the pool. It satisfies "e selected
  at t  <=>  b[e] > margin[t, e]" (up to ties), which is the property the K3 quantile update
  (``get_updated_expert_bias_with_quantile``) relies on. One margin sample per (token row,
  expert) goes to the router's ``qb_histogram``. No aux loss, no z-loss.

The stage routers run inside ``TransformerBlock.forward`` and hand the routing of the micro-batch
to the MoE layers through a module-level stash (PP = 1, no activation recompute of the MoE
layers, no CUDA graphs: checked in ``TransformerConfig``).
"""

from dataclasses import dataclass
from typing import Dict, List, Optional

import torch
import torch.nn.functional as F

# Logit of an expert outside the pool: softmax weight exactly 0 in fp32, finite (no inf - inf).
_OUT_OF_POOL = -1.0e9


# ---------------------------------------------------------------------------------------------
# Pools
# ---------------------------------------------------------------------------------------------
def cape_pools(
    logits: torch.Tensor,
    segment_size: int,
    pool_size: int,
    anchor_topk: int,
    history_weight: float,
    expert_bias: Optional[torch.Tensor] = None,
    return_margin: bool = False,
):
    """Expert pools of every (segment, sample, layer): bool ``[Ns, B, L, E]``, exactly
    ``pool_size`` True per row.

    ``expert_bias`` (``[L, E]``, Quantile Balancing mode): the pool is chosen on
    ``sigmoid(logits) + expert_bias`` instead of the softmax probabilities. With
    ``return_margin`` it also returns the pool margin ``[Ns, B, L, E]`` (fp32): the bias an expert
    would need to be in the pool, ``min(anchor_cut - s_anchor, rest_cut - r)``; an expert is in
    the pool iff its bias is above it (up to ties).

    Args:
        logits: ``[S, B, L, E]`` router logits of every token (``S % segment_size == 0``).
        segment_size: ``S`` of the paper (tokens per segment).
        pool_size: ``P``.
        anchor_topk: ``K`` slots taken from the anchor alone (``0 <= K <= P``).
        history_weight: ``λ`` of Eq. (1).

    No gradient flows through the pool choice.
    """
    S, B, L, E = logits.shape
    if S % segment_size != 0:
        raise ValueError(
            f"CAPE: sequence length {S} is not a multiple of the segment size {segment_size}"
        )
    if not 0 <= anchor_topk <= pool_size <= E:
        raise ValueError(f"CAPE: need 0 <= K ({anchor_topk}) <= P ({pool_size}) <= E ({E})")
    if return_margin and expert_bias is None:
        raise ValueError("CAPE: the pool margin needs expert_bias (Quantile Balancing mode)")
    if return_margin and pool_size >= E:
        raise ValueError(f"CAPE: Quantile Balancing needs pool_size ({pool_size}) < E ({E})")
    ns = S // segment_size
    with torch.no_grad():
        z = logits.detach().float()
        p = torch.softmax(z, dim=-1) if expert_bias is None else torch.sigmoid(z)
        p = p.view(ns, segment_size, B, L, E)
        anchor = p[:, 0]  # [Ns, B, L, E]
        seg_mean = p.mean(dim=1)
        # Eq. (1). Segment 0 has no history: r = p_anchor, i.e. the pool is the anchor's top-P.
        r = anchor.clone()
        if ns > 1:
            r[1:] = (1.0 - history_weight) * anchor[1:] + history_weight * seg_mean[:-1]
        if expert_bias is None:
            anchor_sel, r_sel = anchor, r
        else:
            if tuple(expert_bias.shape) != (L, E):
                raise ValueError(
                    f"CAPE: expert_bias must be [{L}, {E}], got {tuple(expert_bias.shape)}"
                )
            bias = expert_bias.detach().float()
            anchor_sel, r_sel = anchor + bias, r + bias
        neg_inf = float("-inf")
        pool = torch.zeros(ns, B, L, E, dtype=torch.bool, device=logits.device)
        if anchor_topk > 0:
            pool.scatter_(-1, anchor_sel.topk(anchor_topk, dim=-1).indices, True)
        rest = pool_size - anchor_topk
        if rest > 0:
            pool.scatter_(-1, r_sel.masked_fill(pool, neg_inf).topk(rest, dim=-1).indices, True)
        if not return_margin:
            return pool
        margin = torch.full_like(anchor, float("inf"))
        if anchor_topk > 0:
            # (K+1)-th biased anchor score = the best expert outside the anchor slots.
            anchor_cut = anchor_sel.topk(anchor_topk + 1, dim=-1).values[..., -1:]
            margin = anchor_cut - anchor
        if rest > 0:
            rest_cut = r_sel.masked_fill(pool, neg_inf).amax(dim=-1, keepdim=True)
            margin = torch.minimum(margin, rest_cut - r)
    return pool, margin


def cape_qb_select(
    logits: torch.Tensor,
    pool_rows: torch.Tensor,
    pool_margin_rows: torch.Tensor,
    topk: int,
    expert_bias: torch.Tensor,
    qb_histogram: Optional[torch.Tensor] = None,
    qb_bin_bounds: Optional[torch.Tensor] = None,
    qb_count_mask: Optional[torch.Tensor] = None,
):
    """Quantile Balancing (Kimi K3, global batch) token routing of one CAPE layer.

    Args:
        logits: ``[N, E]`` full router logits of the token rows (grad).
        pool_rows: bool ``[N, E]``, the pool of each row's segment.
        pool_margin_rows: fp32 ``[N, E]``, the pool margin of each row's segment (``cape_pools``).
        topk: experts per token.
        expert_bias: ``[E]`` K3 bias of this layer.
        qb_histogram: int32 ``[E, bins]``; given (with ``qb_bin_bounds`` fp32 ``[2]``) every row
            adds one margin sample per expert. ``qb_count_mask`` (bool ``[N]``) leaves rows out.

    Returns ``(scores [N, E] fp32 with grad, top_indices [N, topk] int64)``: selection = top-k of
    ``sigmoid(logits) + expert_bias`` inside the pool; ``scores`` are the unbiased sigmoid scores.
    """
    num_tokens, num_experts = logits.shape
    scores = torch.sigmoid(logits.float())
    with torch.no_grad():
        bias = expert_bias.detach().float()
        biased = (scores.detach() + bias).masked_fill(~pool_rows, float("-inf"))
        top = torch.topk(biased, min(topk + 1, num_experts), dim=1, sorted=True)
        top_indices = top.indices[:, :topk]
        if qb_histogram is not None:
            if qb_bin_bounds is None:
                raise ValueError("CAPE: qb_histogram needs qb_bin_bounds")
            # (k+1)-th biased score inside the pool; -inf when the pool has only k experts (then
            # every pool member is selected and the pool margin alone decides).
            if top.values.shape[1] > topk:
                token_cut = top.values[:, topk : topk + 1]
            else:
                token_cut = torch.full_like(biased[:, :1], float("-inf"))
            margin = torch.maximum(token_cut - scores.detach(), pool_margin_rows.float())
            num_bins = qb_histogram.shape[1]
            lower, upper = qb_bin_bounds.unbind()
            margin = torch.minimum(torch.maximum(margin, lower), upper)  # also removes +-inf
            bin_indices = torch.floor((margin - lower) * (num_bins / (upper - lower))).to(
                torch.int64
            )
            bin_indices.clamp_(0, num_bins - 1)
            expert_offsets = (
                torch.arange(num_experts, device=logits.device, dtype=torch.int64) * num_bins
            )
            flat_indices = (bin_indices + expert_offsets).reshape(-1)
            if qb_count_mask is None:
                counts = torch.ones_like(flat_indices, dtype=torch.int32)
            else:
                counts = (
                    qb_count_mask.to(torch.int32)[:, None]
                    .expand(num_tokens, num_experts)
                    .reshape(-1)
                )
            qb_histogram.view(-1).scatter_add_(0, flat_indices, counts)
    return scores, top_indices


def cape_pool_reuse(pool: torch.Tensor) -> torch.Tensor:
    """Mean fraction of a segment's pool that was already in the previous segment's pool (the
    reuse rate ``r`` of the paper's flash-traffic model, Eq. 3). 0-d, detached; 0 if one segment."""
    if pool.shape[0] < 2:
        return torch.zeros((), device=pool.device)
    kept = (pool[1:] & pool[:-1]).sum(-1).float()
    return (kept / pool[1:].sum(-1).clamp_min(1).float()).mean()


def cape_out_of_pool_mass(logits: torch.Tensor, pool: torch.Tensor, segment_size: int):
    """Mean probability mass that the unrestricted softmax puts outside the pool (how much the
    pool constrains token routing). 0-d, detached."""
    S, B, L, E = logits.shape
    p = torch.softmax(logits.detach().float(), dim=-1).view(-1, segment_size, B, L, E)
    inside = (p * pool.unsqueeze(1)).sum(-1)
    return 1.0 - inside.mean()


# ---------------------------------------------------------------------------------------------
# Stage router
# ---------------------------------------------------------------------------------------------
class CapeStageRouter(torch.nn.Module):
    """Router of one stage: RMSNorm -> Linear(H -> R) -> SiLU -> one bias-free head per MoE layer
    of the stage. ``[S, B, H] -> [S, B, L_stage, E]`` fp32 logits.

    The matrices are router-like parameters: fp32 at creation, ``init_method``, stored in
    ``params_dtype``, fp32 compute, ``use_muon = False`` when the routers skip Muon. The heads
    are stacked ``[L_stage * E, R]`` with ``hyperball_head_split = (0, E)`` so that MuonH treats
    each layer's head as its own matrix (as for the Stepped mask generator).
    """

    def __init__(
        self,
        hidden: int,
        router_hidden: int,
        num_layers: int,
        num_experts: int,
        eps: float = 1e-5,
        init_method=None,
        params_dtype: torch.dtype = torch.float32,
        skip_muon: bool = False,
    ):
        super().__init__()
        self.hidden = hidden
        self.router_hidden = router_hidden
        self.num_layers = num_layers
        self.num_experts = num_experts
        self.eps = eps
        self.norm_weight = torch.nn.Parameter(torch.ones(hidden, dtype=params_dtype))
        proj = torch.empty((router_hidden, hidden), dtype=torch.float32)
        heads = torch.empty((num_layers * num_experts, router_hidden), dtype=torch.float32)
        for w in (proj, heads):
            if init_method is not None:
                init_method(w)
            else:
                torch.nn.init.normal_(w, std=w.shape[1] ** -0.5)
        self.proj_weight = torch.nn.Parameter(proj.to(dtype=params_dtype))
        self.heads_weight = torch.nn.Parameter(heads.to(dtype=params_dtype))
        for w in (self.norm_weight, self.proj_weight, self.heads_weight):
            setattr(w, 'sequence_parallel', False)
        if skip_muon:
            setattr(self.proj_weight, 'use_muon', False)
            setattr(self.heads_weight, 'use_muon', False)
        else:
            setattr(self.heads_weight, 'hyperball_head_split', (0, num_experts))

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        assert hidden_states.dim() == 3, f"need [S, B, H], got {tuple(hidden_states.shape)}"
        S, B, _ = hidden_states.shape
        x = hidden_states.float()
        x = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps) * self.norm_weight.float()
        x = F.silu(F.linear(x, self.proj_weight.float()))
        logits = F.linear(x, self.heads_weight.float())
        return logits.view(S, B, self.num_layers, self.num_experts)


def cape_stage_layout(moe_layer_freq: List[int], num_stages: int):
    """``(n_dense, [(after_layer, [layer numbers of the stage]), ...])`` with 1-based layer
    numbers: stage ``i`` is routed from the output of layer ``after_layer``."""
    n_dense = next((i for i, f in enumerate(moe_layer_freq) if f), len(moe_layer_freq))
    n_moe = len(moe_layer_freq) - n_dense
    if n_moe % num_stages != 0:
        raise ValueError(f"CAPE: {n_moe} MoE layers do not split into {num_stages} equal stages")
    per = n_moe // num_stages
    stages = []
    for i in range(num_stages):
        first = n_dense + i * per + 1
        stages.append((first - 1, list(range(first, first + per))))
    return n_dense, stages


# ---------------------------------------------------------------------------------------------
# Routing of one micro-batch, handed from TransformerBlock to the MoE layers
# ---------------------------------------------------------------------------------------------
@dataclass
class CapeLayerRouting:
    """Routing of one MoE layer for the micro-batch being run.

    ``logits`` ``[S, B, E]`` fp32 with grad (all experts), ``pool`` bool ``[Ns, B, E]``,
    ``pool_margin`` fp32 ``[Ns, B, E]`` in Quantile Balancing mode (else None)."""

    logits: torch.Tensor
    pool: torch.Tensor
    segment_size: int
    pool_margin: Optional[torch.Tensor] = None


_CAPE_ROUTING: Dict[int, CapeLayerRouting] = {}


def clear_cape_routing() -> None:
    _CAPE_ROUTING.clear()


def set_cape_routing(layer_number: int, routing: CapeLayerRouting) -> None:
    _CAPE_ROUTING[layer_number] = routing


def get_cape_routing(layer_number: int) -> Optional[CapeLayerRouting]:
    return _CAPE_ROUTING.get(layer_number)


def run_cape_stage(
    router: CapeStageRouter,
    hidden_states: torch.Tensor,
    layer_numbers: List[int],
    segment_size: int,
    pool_size: int,
    anchor_topk: int,
    history_weight: float,
    expert_bias: Optional[torch.Tensor] = None,
):
    """Logits and pools of one stage; stashes one ``CapeLayerRouting`` per layer of the stage.
    ``expert_bias`` (``[L, E]``, the K3 biases of the stage's layers) selects the Quantile
    Balancing pools. Returns ``(logits [S, B, L, E], pool [Ns, B, L, E])``."""
    logits = router(hidden_states)
    margin = None
    if expert_bias is None:
        pool = cape_pools(logits, segment_size, pool_size, anchor_topk, history_weight)
    else:
        pool, margin = cape_pools(
            logits, segment_size, pool_size, anchor_topk, history_weight,
            expert_bias=expert_bias, return_margin=True,
        )
    for i, layer_number in enumerate(layer_numbers):
        set_cape_routing(
            layer_number,
            CapeLayerRouting(
                logits[:, :, i],
                pool[:, :, i],
                segment_size,
                None if margin is None else margin[:, :, i],
            ),
        )
    return logits, pool


# ---------------------------------------------------------------------------------------------
# TensorBoard statistics: cape/pool_reuse, cape/out_of_pool_mass
# ---------------------------------------------------------------------------------------------
class CapeStatsTracker:
    """Means over the stages and micro-batches of a step (and over all ranks at report time).
    Detached device scalars, no host sync until ``report``."""

    NAMES = ("cape/pool_reuse", "cape/out_of_pool_mass")

    def __init__(self):
        self._sums: Optional[torch.Tensor] = None
        self._count = 0

    def record(self, pool_reuse: torch.Tensor, out_of_pool_mass: torch.Tensor):
        vals = torch.stack([pool_reuse.detach().float(), out_of_pool_mass.detach().float()])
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
        return f" cape pool_reuse: {values[0]:.3f} | out_of_pool_mass: {values[1]:.3f} |"

    def clear(self) -> None:
        self._sums = None
        self._count = 0


_CAPE_STATS: Optional[CapeStatsTracker] = None


def get_cape_stats_tracker() -> CapeStatsTracker:
    global _CAPE_STATS
    if _CAPE_STATS is None:
        _CAPE_STATS = CapeStatsTracker()
    return _CAPE_STATS


# ---------------------------------------------------------------------------------------------
# Per-layer router
# ---------------------------------------------------------------------------------------------
from megatron.core.inference.utils import InferenceMode  # noqa: E402
from megatron.core.transformer.moe.router import TopKRouter  # noqa: E402


class CapeRouter(TopKRouter):
    """Router of one CAPE MoE layer: takes its logits and pool from the stage router
    (``get_cape_routing``) and runs the stock top-k routing inside the pool. It has NO gate weight.

    ``gating`` returns the full logits; ``apply_z_loss`` (the first step of ``routing``) puts the
    z-loss on them and then masks the experts outside the pool, so the top-k, the softmax over the
    selected logits and the aux-loss scores all see the pool-restricted logits.

    With ``quantile_balancing`` the logits stay unmasked and ``quantile_balancing`` runs
    ``cape_qb_select`` (biased top-k inside the pool, K3 margin histogram into this router's
    ``qb_histogram``; ``expert_bias`` is updated once per global batch by the stock
    ``finalize_model_grads`` code, which also resets the histogram).
    """

    def __init__(self, config, pg_collection=None, is_mtp_layer: bool = False,
                 hash_moe_layer_threshold: Optional[int] = None) -> None:
        super().__init__(
            config=config,
            pg_collection=pg_collection,
            is_mtp_layer=is_mtp_layer,
            hash_moe_layer_threshold=hash_moe_layer_threshold,
        )
        del self.weight
        self.weight = None
        if self.bias is not None:
            del self.bias
            self.bias = None
        if self.tp_group.size() > 1 or self.cp_group.size() > 1:
            raise ValueError("CAPE routing supports only TP = 1 and CP = 1 process groups.")
        self._pool_rows: Optional[torch.Tensor] = None
        self._pool_margin_rows: Optional[torch.Tensor] = None
        self._cape_qb = self.routing_type == "quantile_balancing"

    def reset_parameters(self):
        if getattr(self, 'weight', None) is not None:
            super().reset_parameters()

    def gating(self, input: torch.Tensor):
        """Full logits ``[S, B, E]`` of this layer from the stage router; remembers the pool rows."""
        assert input.dim() == 3, f"CAPE routing needs [S, B, H] input, got {tuple(input.shape)}"
        seq_length, bsz = input.shape[:2]
        routing = get_cape_routing(self.layer_number)
        if routing is None:
            raise RuntimeError(
                f"no CAPE routing for layer {self.layer_number} in this forward (TransformerBlock "
                "runs the stage router before the first layer of each stage)"
            )
        if tuple(routing.logits.shape[:2]) != (seq_length, bsz):
            raise RuntimeError(
                f"CAPE routing for {tuple(routing.logits.shape[:2])} does not match the router "
                f"input {(seq_length, bsz)}"
            )
        seg = routing.segment_size
        ns, _, num_experts = routing.pool.shape
        # [Ns, B, E] -> token rows [S * B, E] in the router's row order (row = s * B + b).
        self._pool_rows = (
            routing.pool.unsqueeze(1)
            .expand(ns, seg, bsz, num_experts)
            .reshape(seq_length * bsz, num_experts)
        )
        self._pool_margin_rows = None
        if self._cape_qb:
            assert routing.pool_margin is not None, (
                "CAPE: Quantile Balancing needs the pool margin (TransformerBlock passes the "
                "layers' expert_bias to the stage router)"
            )
            self._pool_margin_rows = (
                routing.pool_margin.unsqueeze(1)
                .expand(ns, seg, bsz, num_experts)
                .reshape(seq_length * bsz, num_experts)
            )
        return routing.logits

    def apply_z_loss(self, logits, padding_mask: Optional[torch.Tensor] = None):
        """z-loss on the full logits, then the pool mask (``logits`` is ``[S * B, E]`` here)."""
        logits = super().apply_z_loss(logits, padding_mask=padding_mask)
        if self._cape_qb:
            return logits  # unmasked: quantile_balancing() needs the scores outside the pool
        pool_rows, self._pool_rows = self._pool_rows, None
        assert pool_rows is not None and pool_rows.shape == logits.shape, (
            "CAPE: routing() without the pool of this forward"
        )
        return logits.masked_fill(~pool_rows, _OUT_OF_POOL)

    def quantile_balancing(
        self,
        logits: torch.Tensor,
        dense_output: bool = False,
        packed_seq_params=None,
        padding_mask: Optional[torch.Tensor] = None,
    ):
        """Global-batch QB routing inside the pool (``cape_qb_select``); ``logits [S * B, E]``."""
        from megatron.core.transformer.moe.moe_utils import _topk_routing_output

        pool_rows, self._pool_rows = self._pool_rows, None
        margin_rows, self._pool_margin_rows = self._pool_margin_rows, None
        assert (
            pool_rows is not None
            and margin_rows is not None
            and pool_rows.shape == logits.shape
        ), "CAPE: routing() without the pool of this forward"
        # The same gate as TopKRouter.quantile_balancing: each token is recorded exactly once.
        accumulate = self.training and torch.is_grad_enabled() and not self.frozen_expert_bias
        self._maintain_float32_expert_bias()
        scores, top_indices = cape_qb_select(
            logits,
            pool_rows,
            margin_rows,
            self.topk,
            self.expert_bias,
            qb_histogram=self.qb_histogram if accumulate else None,
            qb_bin_bounds=self.qb_bin_bounds if accumulate else None,
            qb_count_mask=(
                ~padding_mask.bool() if accumulate and padding_mask is not None else None
            ),
        )
        selected = torch.gather(scores, dim=1, index=top_indices)
        probs = (
            selected / (selected.sum(dim=-1, keepdim=True) + 1e-20) if self.topk > 1 else selected
        )
        if self.config.moe_router_topk_scaling_factor:
            probs = probs * self.config.moe_router_topk_scaling_factor
        return _topk_routing_output(logits, probs.type_as(logits), top_indices, dense_output)

    def forward(
        self,
        input: torch.Tensor,
        padding_mask: Optional[torch.Tensor] = None,
        input_ids: Optional[torch.Tensor] = None,
        packed_seq_params=None,
    ):
        """Route ``input [S, B, H]`` inside the segment pools. Returns ``(probs, routing_map)``,
        both ``[S * B, num_experts]``."""
        if InferenceMode.is_active():
            raise RuntimeError("CAPE routing has no inference (KV-cache) path.")
        if packed_seq_params is not None:
            raise ValueError("CAPE routing does not support packed (THD) input.")
        return super().forward(
            input, padding_mask=padding_mask, input_ids=input_ids, packed_seq_params=None
        )
