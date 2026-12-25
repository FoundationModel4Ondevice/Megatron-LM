# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
"""LES probe: on-device expert-loading statistics of a trained MoE, measured during evaluation.

LES (Lookahead Expert Scheduling, OpenBMB MiniCPM-V 4.7 / MiniCPM5; llama.cpp-omni
``docs/les/lookahead-expert-scheduling.md``, ``docs/les/les-gguf-format.md``) is an inference
runtime technique, not a training method ("No additional training is needed"): the routed experts
live on flash, each MoE layer keeps a fixed window of resident experts (LRU), and the experts that
block ``b`` will need are guessed one layer ahead and prefetched while block ``b-1`` runs:

    plain LES:  top-d of  router_b( ffn_norm[b-1](t) )      (block b's OWN router on the previous
                block's pre-FFN normed hidden state of the same token; no extra weights)

Computation always follows the model's real token-level routing; a miss is a blocking load of the
right expert, never a wrong expert. So LES does not change model quality, only the loading cost.
This module measures that cost on a checkpoint:

* ``les/recall_d{d}``: fraction of the experts a token really uses at an MoE layer that are in the
  plain-LES prediction of depth ``d`` (routers with a per-layer gate only, i.e. token-level MoE).
* ``les/loads_per_token_n{N}``: expert loads (window misses) per token and MoE layer with an
  ``N``-slot LRU window per layer and no prefetch. Defined for every router that returns a routing
  map (token, chunk, Stepped, CAPE, ...), so it is the common loading-cost metric across runs.
* ``les/expert_replacement``: fraction of a token's expert slots that differ from the previous
  token's (CoSMoEs "ExRep", arXiv 2503.00245 Eq. 4-5), over all MoE layers. Every router.
* ``les/blocking_per_token_n{N}_d{d}``: the loads that the depth-``d`` prefetch did not cover
  (they stay on the critical path). Prefetched experts sit in a separate staging area and do not
  evict residents (as in ``llama-moe-slot.cpp``); they enter the window when they are used.

Not reproduced: MiniCPM5's "native prefetch-routing training" (a trained predictor head
``sigmoid(W_pred . ffn_norm[b-1](t) + W_prev . ffn_norm[b](t-1))``); its training objective is not
published. Decode-only details (prefill makes no prediction) are ignored: every position of an
evaluation row is treated as a decode step.

Usage: ``LesProbe(model).attach()``, run forwards under ``torch.no_grad()`` with
``probe.arm(n)`` to measure the next ``n`` forwards, then ``probe.report(...)`` (collective) and
``probe.detach()``.
"""

from typing import Dict, List, Optional, Sequence

import torch
import torch.nn.functional as F


# ---------------------------------------------------------------------------------------------
# Pure functions
# ---------------------------------------------------------------------------------------------
def routing_map_to_bool(routing_map: torch.Tensor, num_experts: int) -> torch.Tensor:
    """``[N, E]`` bool map from a bool map or from dense top-k indices ``[N, k]`` (-1 = none)."""
    if routing_map.dtype == torch.bool:
        return routing_map
    valid = routing_map >= 0
    out = torch.zeros(routing_map.shape[0], num_experts, dtype=torch.bool, device=routing_map.device)
    return out.scatter_(1, routing_map.long().clamp(min=0), valid)


def les_plain_prediction(
    router_weight: torch.Tensor,
    prev_hidden: torch.Tensor,
    depth: int,
    expert_bias: Optional[torch.Tensor] = None,
    score_function: str = "softmax",
) -> torch.Tensor:
    """Plain LES: indices ``[..., depth]`` (best first) of the top experts of block ``b``'s router
    applied to the previous block's pre-FFN hidden state ``prev_hidden [..., H]``.

    ``expert_bias`` is added the way the router adds it when it selects: to the sigmoid scores
    for ``score_function="sigmoid"`` (score-space expert bias / Quantile Balancing, e.g.
    ``token_qb``), else to the logits."""
    logits = F.linear(prev_hidden.float(), router_weight.float())
    if expert_bias is not None:
        if score_function == "sigmoid":
            logits = torch.sigmoid(logits)
        logits = logits + expert_bias.float()
    return logits.topk(depth, dim=-1).indices


def prefetch_recall(true_map: torch.Tensor, pred_idx: torch.Tensor) -> torch.Tensor:
    """``[hit, used]`` (float64): how many really used experts (``true_map [..., E]`` bool) are in
    the prediction ``pred_idx [..., d]``."""
    pred = torch.zeros_like(true_map).scatter_(-1, pred_idx, True)
    return torch.stack([(true_map & pred).sum(), true_map.sum()]).double()


def lru_window_loads(
    maps: torch.Tensor,
    slots: Sequence[int],
    pred_idx: Optional[torch.Tensor] = None,
    depths: Sequence[int] = (),
):
    """Simulate a per-layer LRU window of resident experts over a sequence.

    Args:
        maps: bool ``[S, B, L, E]``: experts used by token ``s`` of sample ``b`` at MoE layer ``l``.
        slots: window sizes ``N`` (experts kept resident per layer), each >= 1.
        pred_idx: optional ``[S, B, L, D]`` prefetch predictions (best first), ``D >= max(depths)``.
        depths: prefetch depths ``d``.

    Returns:
        ``(loads [len(slots)], blocking [len(slots), len(depths)])`` float64 counts over all
        (token, sample, layer): a load = a used expert that is not among the ``N`` most recently
        used experts of its layer (the window starts empty); blocking = a load that the depth-``d``
        prediction of that token did not contain.
    """
    S, B, L, E = maps.shape
    slots = list(slots)
    depths = list(depths)
    max_n = min(max(slots), E)
    dev = maps.device
    last_used = torch.full((B, L, E), -1.0, device=dev)
    loads = torch.zeros(len(slots), dtype=torch.float64, device=dev)
    blocking = torch.zeros(len(slots), len(depths), dtype=torch.float64, device=dev)
    for t in range(S):
        need = maps[t]
        recent = last_used.topk(max_n, dim=-1)  # most recent first
        seen = recent.values >= 0
        pred_masks = []
        for d in depths:
            pred_masks.append(
                torch.zeros(B, L, E, dtype=torch.bool, device=dev).scatter_(
                    -1, pred_idx[t][..., :d], True
                )
            )
        for i, n in enumerate(slots):
            n = min(n, E)
            resident = torch.zeros(B, L, E, dtype=torch.bool, device=dev).scatter_(
                -1, recent.indices[..., :n], seen[..., :n]
            )
            miss = need & ~resident
            loads[i] += miss.sum()
            for j, pm in enumerate(pred_masks):
                blocking[i, j] += (miss & ~pm).sum()
        # Order inside a token is arbitrary but fixed: later expert ids count as more recent.
        stamp = t + torch.arange(E, device=dev, dtype=torch.float32) / (2.0 * E)
        last_used = torch.where(need, stamp.expand(B, L, E), last_used)
    return loads, blocking


# ---------------------------------------------------------------------------------------------
# Probe
# ---------------------------------------------------------------------------------------------
class LesProbe:
    """Hooks on the decoder layers of a GPT model. Collects, for the armed forwards, the routing
    maps of every MoE layer and the plain-LES predictions, and accumulates the statistics."""

    def __init__(self, model, depths: Sequence[int] = (4, 8, 16), slots: Sequence[int] = (4, 8, 16)):
        from megatron.core.utils import get_attr_wrapped_model

        self.depths = sorted(set(int(d) for d in depths))
        self.slots = sorted(set(int(n) for n in slots))
        decoder = get_attr_wrapped_model(model, "decoder")
        self.layers = list(decoder.layers)
        self.moe_layers = [l for l in self.layers if getattr(l.mlp, "router", None) is not None]
        self._handles: List = []
        self._armed = 0
        self._active = False
        self._hidden: Dict[int, torch.Tensor] = {}
        self._maps: List[torch.Tensor] = []
        self._preds: List[Optional[torch.Tensor]] = []
        self._zero()

    def _zero(self):
        nd, nn = len(self.depths), len(self.slots)
        # recall: [d, 2] (hit, used); loads: [n]; blocking: [n, d]; tokens: [2] (all routers,
        # LES-capable routers) = token x layer rows seen.
        self.recall = torch.zeros(nd, 2, dtype=torch.float64)
        self.loads = torch.zeros(nn, dtype=torch.float64)
        self.loads_les = torch.zeros(nn, dtype=torch.float64)
        self.blocking = torch.zeros(nn, nd, dtype=torch.float64)
        self.rows = torch.zeros(2, dtype=torch.float64)
        # expert replacement between consecutive tokens (CoSMoEs ExRep): [replaced, slots]
        self.exrep = torch.zeros(2, dtype=torch.float64)

    # -- hooks ------------------------------------------------------------------------------
    def attach(self):
        first, last = self.layers[0], self.moe_layers[-1] if self.moe_layers else None
        for layer in self.layers:
            self._handles.append(layer.mlp.register_forward_pre_hook(self._make_mlp_hook(layer)))
        for layer in self.moe_layers:
            self._handles.append(
                layer.mlp.router.register_forward_hook(
                    self._make_router_hook(layer, layer is last)
                )
            )
        self._first = first
        return self

    def detach(self):
        for h in self._handles:
            h.remove()
        self._handles = []
        self._hidden.clear()
        self._maps, self._preds = [], []

    def arm(self, num_forwards: int):
        """Measure the next ``num_forwards`` forwards (each = one micro-batch)."""
        self._armed = num_forwards

    def _make_mlp_hook(self, layer):
        def hook(module, args):
            if layer is self._first:
                self._active = self._armed > 0
                self._hidden.clear()
                self._maps, self._preds = [], []
            if self._active and args and torch.is_tensor(args[0]) and args[0].dim() == 3:
                self._hidden[layer.layer_number] = args[0].detach()
                self._hidden.pop(layer.layer_number - 2, None)

        return hook

    def _make_router_hook(self, layer, is_last: bool):
        def hook(module, args, output):
            if not self._active:
                return
            x = args[0]
            if not (torch.is_tensor(x) and x.dim() == 3):
                self._active = False  # packed / unexpected input: skip this forward
                return
            seq, bsz = x.shape[:2]
            num_experts = module.config.num_moe_experts
            rmap = routing_map_to_bool(output[1].detach(), num_experts)
            if rmap.shape[0] != seq * bsz:
                self._active = False
                return
            self._maps.append(rmap.view(seq, bsz, num_experts))
            pred = None
            weight = getattr(module, "weight", None)
            prev = self._hidden.get(layer.layer_number - 1)
            if (
                torch.is_tensor(weight)
                and weight.dim() == 2
                and prev is not None
                and prev.shape == x.shape
                and self._plain_token_router(module)
            ):
                pred = les_plain_prediction(
                    weight, prev, min(max(self.depths), num_experts),
                    getattr(module, "expert_bias", None),
                    getattr(module, "score_function", "softmax"),
                )
            self._preds.append(pred)
            if is_last:
                self._finish_forward()

        return hook

    @staticmethod
    def _plain_token_router(module) -> bool:
        """True for a per-token router with its own gate (LES predicts that gate one layer early).
        Chunk / marker routing reads the gate at another position, so plain LES does not apply."""
        cfg = module.config
        return (
            getattr(cfg, "moe_chunk_size", None) is None
            and not getattr(cfg, "moe_stepped", False)
            and not getattr(cfg, "moe_cape", False)
        )

    def _finish_forward(self):
        self._armed -= 1
        self._active = False
        maps = torch.stack(self._maps, dim=2)  # [S, B, L, E]
        S, B, L, E = maps.shape
        dev = maps.device
        loads, _ = lru_window_loads(maps, self.slots)
        self.loads += loads.cpu()
        self.rows[0] += S * B * L
        if S > 1:
            self.exrep += torch.stack(
                [(maps[1:] != maps[:-1]).sum().double() / 2.0, maps[1:].sum().double()]
            ).cpu()
        les = [i for i, p in enumerate(self._preds) if p is not None]
        if les:
            idx = torch.tensor(les, device=dev)
            maps_les = maps.index_select(2, idx)
            preds = torch.stack([self._preds[i] for i in les], dim=2)  # [S, B, L', D]
            for j, d in enumerate(self.depths):
                self.recall[j] += prefetch_recall(maps_les, preds[..., :d]).cpu()
            loads_les, blocking = lru_window_loads(maps_les, self.slots, preds, self.depths)
            self.loads_les += loads_les.cpu()
            self.blocking += blocking.cpu()
            self.rows[1] += S * B * len(les)
        self._hidden.clear()
        self._maps, self._preds = [], []

    # -- report -----------------------------------------------------------------------------
    def report(self, iteration: int, writer=None, group=None, printer=print) -> Dict[str, float]:
        """All-reduce over ``group`` (collective: every rank must call it), log, reset."""
        flat = torch.cat(
            [
                self.exrep,
                self.recall.flatten(),
                self.loads,
                self.loads_les,
                self.blocking.flatten(),
                self.rows,
            ]
        )
        if torch.distributed.is_available() and torch.distributed.is_initialized():
            flat = flat.cuda() if torch.cuda.is_available() else flat
            torch.distributed.all_reduce(flat, group=group)
            flat = flat.cpu()
        nd, nn = len(self.depths), len(self.slots)
        exrep, flat = flat[:2], flat[2:]
        recall = flat[: 2 * nd].view(nd, 2)
        loads = flat[2 * nd : 2 * nd + nn]
        loads_les = flat[2 * nd + nn : 2 * nd + 2 * nn]
        blocking = flat[2 * nd + 2 * nn : 2 * nd + 2 * nn + nn * nd].view(nn, nd)
        rows_all, rows_les = flat[-2].item(), flat[-1].item()
        out: Dict[str, float] = {}
        if rows_all > 0:
            out["les/expert_replacement"] = exrep[0].item() / max(exrep[1].item(), 1.0)
            for i, n in enumerate(self.slots):
                out[f"les/loads_per_token_n{n}"] = loads[i].item() / rows_all
        if rows_les > 0:
            for j, d in enumerate(self.depths):
                out[f"les/recall_d{d}"] = recall[j, 0].item() / max(recall[j, 1].item(), 1.0)
            for i, n in enumerate(self.slots):
                out[f"les/token_loads_per_token_n{n}"] = loads_les[i].item() / rows_les
                for j, d in enumerate(self.depths):
                    out[f"les/blocking_per_token_n{n}_d{d}"] = blocking[i, j].item() / rows_les
        self._zero()
        if out:
            printer(
                f"[les] iteration {iteration}: token x layer rows {int(rows_all):,} "
                f"(plain-LES capable {int(rows_les):,})\n"
                + "\n".join(f"  {k:<36s} {v:.4f}" for k, v in out.items())
            )
            if writer is not None:
                for k, v in out.items():
                    writer.add_scalar(k, v, iteration)
        return out
