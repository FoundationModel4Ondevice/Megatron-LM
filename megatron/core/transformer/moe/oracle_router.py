# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
"""Oracle-MoE (simplified) routers and the a_t collector.

Oracle-MoE (Zhou et al., ICML 2025, PMLR 267:78633) routes a token by the nearest cluster centre of
its *semantic-group embedding* in a low-dimensional "oracle space" built once after a short token-MoE
warm-up (SVD + K-means). Our re-implementation (docs/plans/2026-12-25-oracle-moe-design.md) replaces
the semantic-group mean by the same layer's attention output ``a_t``: the tensor right before
``linear_proj`` (after XSA and the output gate), ``num_attention_heads * kv_channels`` wide, detached.
Attention hands it to the layer's router through ``Attention.oracle_sink`` (wired in
``TransformerLayer.__init__``), so both the plain and the EP-overlap layer paths see it.

Two routers (``--moe-oracle-routing``):

* ``centroid`` (variant B, ``OracleCentroidRouter``): no gate weight.
  ``logits = scale * cos(normalize((a_t - mean) @ proj), centroids)`` under ``no_grad`` with fixed
  fp32 buffers ``oracle_mean [D]``, ``oracle_proj [D, r]``, ``oracle_centroids [E, r]`` (unit rows)
  written once by ``examples/moe_baselines/tools/oracle_init.py``. The rest is the stock
  ``TopKRouter.routing`` (sigmoid top-k: the k nearest centres; weights = their sigmoid scores
  normalized to sum 1). No router gradient (the paper's argmin has none either).
* ``learned`` (variant A, ``OracleLearnedRouter``, StickyMoE §5.3's simplified Oracle-MoE): the gate
  is a learned ``Linear(D -> E)`` on the detached ``a_t`` instead of ``Linear(H -> E)`` on the MoE
  input. Routing (QB, score function, top-k) is the stock ``TopKRouter``.

Collector (``--moe-oracle-collect <prefix>``): each MoE layer's ``a_t`` rows, sampled at random from
the first ``moe_oracle_collect_seqs / world`` sequences each rank sees, are written to
``<prefix>.rank<r>.pt`` once every layer has its quota (``oracle_fit.py`` reads them).
"""
import math
import os
from typing import Callable, Dict, Optional

import torch

from megatron.core.transformer.moe.moe_logging import get_moe_metrics_tracker
from megatron.core.transformer.moe.router import TopKRouter

ORACLE_SWITCH_METRICS = ("oracle_switch_top1", "oracle_switch_top4")
ORACLE_CENTROID_METRICS = ("oracle_assign_cos", "oracle_margin")


def oracle_input_dim(config) -> int:
    """Width of a_t: the attention output before linear_proj (query projection size)."""
    kv = config.kv_channels if config.kv_channels is not None else (
        config.hidden_size // config.num_attention_heads
    )
    return config.num_attention_heads * kv


# ------------------------------------------------------------------------------------------------
# Pure functions
# ------------------------------------------------------------------------------------------------
def oracle_logits(
    a: torch.Tensor,
    mean: torch.Tensor,
    proj: torch.Tensor,
    centroids: torch.Tensor,
    scale: float,
) -> torch.Tensor:
    """``scale * cos(normalize((a - mean) @ proj), centroids)`` in fp32.

    a: ``[..., D]``; mean ``[D]``; proj ``[D, r]``; centroids ``[E, r]`` (unit rows). Returns
    ``[..., E]`` in ``[-scale, scale]``. A row whose projection is 0 gets all-zero logits (no NaN).
    """
    x = (a.float() - mean.float()) @ proj.float()
    x = torch.nn.functional.normalize(x, dim=-1, eps=1e-12)
    return scale * (x @ centroids.float().t())


def topk_switch_counts(routing_map_sbe: torch.Tensor, top1_sb: torch.Tensor):
    """Adjacent-token expert switches along the sequence axis (never across batch rows).

    routing_map_sbe: bool ``[S, B, E]`` (the k selected experts); top1_sb: ``[S, B]`` top-1 expert.
    Returns (mean number of experts in the set at t that were not in the set at t-1,
    fraction of pairs whose top-1 changed); both over the ``(S - 1) * B`` pairs. 0 when S < 2.
    """
    if routing_map_sbe.shape[0] < 2:
        z = torch.zeros((), device=routing_map_sbe.device)
        return z, z
    new = (routing_map_sbe[1:] & ~routing_map_sbe[:-1]).sum(-1).float().mean()
    sw1 = (top1_sb[1:] != top1_sb[:-1]).float().mean()
    return new, sw1


# ------------------------------------------------------------------------------------------------
# a_t hand-off (attention -> router of the same layer)
# ------------------------------------------------------------------------------------------------
class _OracleInputMixin:
    """One-slot hand-off: attention sets a_t, the next routing call of the layer consumes it."""

    def _init_oracle_slot(self, config) -> None:
        self.oracle_input_dim = oracle_input_dim(config)
        self._oracle_input: Optional[torch.Tensor] = None
        if self.tp_group.size() > 1 or self.cp_group.size() > 1:
            raise ValueError("Oracle routing supports only TP = 1 and CP = 1 process groups.")

    def set_oracle_input(self, a: torch.Tensor) -> None:
        """Called by the same layer's attention with ``a_t`` ``[S, B, D]`` (detached)."""
        if self._oracle_input is not None:
            raise RuntimeError(
                f"Oracle router (layer {self.layer_number}): a new attention output arrived before "
                "the previous one was routed (forward order attention -> router broken, e.g. by a "
                "schedule that interleaves micro-batches inside a layer or by recompute)."
            )
        if a.dim() != 3 or a.shape[-1] != self.oracle_input_dim:
            raise RuntimeError(
                f"Oracle router (layer {self.layer_number}): attention output of shape "
                f"{tuple(a.shape)}, expected [S, B, {self.oracle_input_dim}]"
            )
        self._oracle_input = a.detach()

    def _take_oracle_input(self, hidden: torch.Tensor) -> torch.Tensor:
        a = self._oracle_input
        if a is None:
            raise RuntimeError(
                f"Oracle router (layer {self.layer_number}): no attention output to route on "
                "(Attention.oracle_sink not wired, or the router ran twice per attention call)."
            )
        self._oracle_input = None
        if a.shape[:-1] != hidden.shape[:-1]:
            raise RuntimeError(
                f"Oracle router (layer {self.layer_number}): attention output {tuple(a.shape)} does "
                f"not match the MoE input {tuple(hidden.shape)} in [S, B]"
            )
        return a

    def _record_oracle_metric(self, name: str, value: torch.Tensor) -> None:
        num_layers = self.config.num_layers
        if self.config.mtp_num_layers is not None:
            num_layers += self.config.mtp_num_layers
        get_moe_metrics_tracker().record(
            name,
            value.detach().float(),
            self._get_metric_layer_number(),
            num_layers,
            avg_group=self.tp_dp_cp_group,
        )

    def _record_switch_metrics(self, logits_sbe: torch.Tensor, routing_map: torch.Tensor) -> None:
        if not (self.training and torch.is_grad_enabled()):
            return
        S, B, E = logits_sbe.shape
        with torch.no_grad():
            if routing_map.dtype != torch.bool:  # dense [N, k] indices (flex backends)
                valid = routing_map >= 0
                routing_map = (
                    torch.zeros((S * B, E), dtype=torch.int32, device=routing_map.device)
                    .scatter_add_(1, routing_map.long().masked_fill(~valid, 0), valid.to(torch.int32))
                    .bool()
                )
            rmap = routing_map.view(S, B, E)
            # top-1 of the selected set by the raw score (QB bias only changes the set).
            masked = logits_sbe.float().masked_fill(~rmap, float("-inf"))
            new, sw1 = topk_switch_counts(rmap, masked.argmax(-1))
        self._record_oracle_metric("oracle_switch_top4", new)
        self._record_oracle_metric("oracle_switch_top1", sw1)

    def forward(self, input, padding_mask=None, input_ids=None, packed_seq_params=None):
        self._last_logits = None
        probs, routing_map = super().forward(
            input, padding_mask=padding_mask, input_ids=input_ids, packed_seq_params=packed_seq_params
        )
        if self._last_logits is not None:
            self._record_switch_metrics(self._last_logits, routing_map)
            self._last_logits = None
        return probs, routing_map


class OracleCentroidRouter(_OracleInputMixin, TopKRouter):
    """Variant B: fixed oracle-space centroids, no gate weight, no router gradient."""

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
        self._init_oracle_slot(config)
        D, r, E = self.oracle_input_dim, config.moe_oracle_rank, config.num_moe_experts
        dev = torch.cuda.current_device()
        # Zeros until a checkpoint (oracle_init.py) is loaded; routing refuses an all-zero space.
        self.register_buffer("oracle_mean", torch.zeros(D, dtype=torch.float32, device=dev))
        self.register_buffer("oracle_proj", torch.zeros(D, r, dtype=torch.float32, device=dev))
        self.register_buffer("oracle_centroids", torch.zeros(E, r, dtype=torch.float32, device=dev))
        self.oracle_scale = float(config.moe_oracle_scale)
        self._oracle_space_checked = False

    def reset_parameters(self):
        if getattr(self, "weight", None) is not None:
            super().reset_parameters()

    def _maintain_float32_expert_bias(self):
        super()._maintain_float32_expert_bias()
        # Float16Module casts every floating buffer to bf16: keep the oracle space in fp32.
        for name in ("oracle_mean", "oracle_proj", "oracle_centroids"):
            buf = getattr(self, name, None)
            if buf is not None and buf.dtype != torch.float32:
                buf.data = buf.data.to(torch.float32)

    def _check_oracle_space(self) -> None:
        if self._oracle_space_checked:
            return
        norms = self.oracle_centroids.float().norm(dim=-1)
        if not bool(torch.all((norms - 1).abs() < 1e-2)) or not bool(self.oracle_proj.abs().sum() > 0):
            raise RuntimeError(
                f"Oracle router (layer {self.layer_number}): the oracle space is not initialized "
                "(centroids must be unit rows; load a checkpoint written by oracle_init.py)."
            )
        self._oracle_space_checked = True

    def gating(self, input: torch.Tensor):
        a = self._take_oracle_input(input)
        self._check_oracle_space()
        log_metrics = self.training and torch.is_grad_enabled()
        with torch.no_grad():
            logits = oracle_logits(
                a, self.oracle_mean, self.oracle_proj, self.oracle_centroids, self.oracle_scale
            )
            if log_metrics:
                cos = logits / self.oracle_scale
                top = cos.topk(min(self.topk + 1, cos.shape[-1]), dim=-1).values
                self._record_oracle_metric("oracle_assign_cos", top[..., 0].mean())
                self._record_oracle_metric("oracle_margin", (top[..., 0] - top[..., -1]).mean())
        self._last_logits = logits
        return logits


class OracleLearnedRouter(_OracleInputMixin, TopKRouter):
    """Variant A (StickyMoE's simplified Oracle-MoE): learned Linear(D -> E) on detached a_t."""

    def __init__(self, config, pg_collection=None, is_mtp_layer: bool = False,
                 hash_moe_layer_threshold: Optional[int] = None) -> None:
        super().__init__(
            config=config,
            pg_collection=pg_collection,
            is_mtp_layer=is_mtp_layer,
            hash_moe_layer_threshold=hash_moe_layer_threshold,
        )
        self._init_oracle_slot(config)
        # Replace the [E, H] gate by [E, D] (same creation as Router.__init__: fp32, then init).
        del self.weight
        self.weight = torch.nn.Parameter(
            torch.empty((config.num_moe_experts, self.oracle_input_dim), dtype=torch.float32)
        )
        if config.moe_router_skip_muon:
            setattr(self.weight, "use_muon", False)
        if self.bias is not None:
            raise ValueError("Oracle learned router: bias-free gate only (add_bias_linear=False)")
        self.reset_parameters()

    def gating(self, input: torch.Tensor):
        a = self._take_oracle_input(input)
        logits = super().gating(a)
        self._last_logits = logits.detach().view(*a.shape[:-1], -1)
        return logits


# ------------------------------------------------------------------------------------------------
# Collector (forward-only sampling of a_t for oracle_fit.py)
# ------------------------------------------------------------------------------------------------
class OracleCollector:
    """Samples a_t rows per MoE layer and writes ``<prefix>.rank<rank:05d>.pt`` once.

    Layers register by 0-based layer index (the ``decoder.layers.<i>`` index of the checkpoint).
    Per rank: the first ``seqs_per_rank = ceil(seqs / world)`` sequences of every layer, and
    ``rows_per_seq = ceil(rows / (world * seqs_per_rank))`` random distinct positions per sequence
    (CPU generator seeded by seed, rank, layer index and sequence counter: reproducible, and the
    layers draw independent positions).
    """

    def __init__(self, prefix: str, rows: int, seqs: int, seed: int = 1234):
        self.prefix = prefix
        self.rows = int(rows)
        self.seqs = int(seqs)
        self.seed = int(seed)
        self.layers: Dict[int, dict] = {}
        self.written: Optional[str] = None
        self._rank = None
        self._world = None

    def register(self, layer_index: int) -> None:
        self.layers.setdefault(layer_index, {"seen": 0, "rows": [], "pos": []})

    def _dist(self):
        if self._rank is None:
            if torch.distributed.is_available() and torch.distributed.is_initialized():
                self._rank = torch.distributed.get_rank()
                self._world = torch.distributed.get_world_size()
            else:
                self._rank, self._world = 0, 1
        return self._rank, self._world

    def quotas(self):
        _, world = self._dist()
        seqs_per_rank = max(1, math.ceil(self.seqs / world))
        rows_per_seq = max(1, math.ceil(self.rows / (world * seqs_per_rank)))
        return seqs_per_rank, rows_per_seq

    def record(self, layer_index: int, a: torch.Tensor) -> None:
        if self.written is not None:
            return
        st = self.layers[layer_index]
        seqs_per_rank, rows_per_seq = self.quotas()
        if st["seen"] >= seqs_per_rank:
            return
        rank, _ = self._dist()
        S, B, D = a.shape
        n = min(rows_per_seq, S)
        with torch.no_grad():
            for b in range(B):
                if st["seen"] >= seqs_per_rank:
                    break
                g = torch.Generator().manual_seed(
                    self.seed * 1_000_003 + rank * 10_007 + layer_index * 101 + st["seen"]
                )
                pos = torch.randperm(S, generator=g)[:n].sort().values
                st["rows"].append(a[pos.to(a.device), b].to("cpu", torch.bfloat16))
                st["pos"].append(pos)
                st["seen"] += 1
        if all(s["seen"] >= seqs_per_rank for s in self.layers.values()):
            self.write()

    def write(self) -> str:
        rank, world = self._dist()
        seqs_per_rank, rows_per_seq = self.quotas()
        out = {
            "layers": {i: torch.cat(s["rows"]) for i, s in self.layers.items() if s["rows"]},
            "positions": {i: torch.stack(s["pos"]) for i, s in self.layers.items() if s["pos"]},
            "meta": {
                "rank": rank,
                "world": world,
                "seqs_per_rank": seqs_per_rank,
                "rows_per_seq": rows_per_seq,
                "seed": self.seed,
                "layer_index": "0-based decoder.layers.<i> index",
            },
        }
        path = f"{self.prefix}.rank{rank:05d}.pt"
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        tmp = path + ".tmp"
        torch.save(out, tmp)
        os.replace(tmp, path)
        self.written = path
        for s in self.layers.values():
            s["rows"], s["pos"] = [], []
        print(f"[oracle-collect] rank {rank}: wrote {path} ({len(out['layers'])} layers)", flush=True)
        return path


_COLLECTOR: Optional[OracleCollector] = None


def get_oracle_collector(config) -> OracleCollector:
    """The process-wide collector for ``config.moe_oracle_collect`` (created on first use)."""
    global _COLLECTOR
    if _COLLECTOR is None or _COLLECTOR.prefix != config.moe_oracle_collect:
        _COLLECTOR = OracleCollector(
            config.moe_oracle_collect,
            config.moe_oracle_collect_rows,
            config.moe_oracle_collect_seqs,
        )
    return _COLLECTOR


def reset_oracle_collector() -> None:
    global _COLLECTOR
    _COLLECTOR = None


def oracle_sink_for_layer(config, layer, layer_index: int) -> Optional[Callable]:
    """The callable Attention should hand a_t to for this MoE layer, or None."""
    if getattr(config, "moe_oracle_routing", None) is not None:
        router = getattr(layer.mlp, "router", None)
        if not isinstance(router, _OracleInputMixin):
            raise RuntimeError(f"layer {layer_index}: moe_oracle_routing set but router is {type(router)}")
        return router.set_oracle_input
    if getattr(config, "moe_oracle_collect", None):
        collector = get_oracle_collector(config)
        collector.register(layer_index)
        return lambda a, _c=collector, _i=layer_index: _c.record(_i, a)
    return None
