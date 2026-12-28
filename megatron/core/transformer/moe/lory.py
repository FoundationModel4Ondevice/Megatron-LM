# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
"""Lory: fully differentiable MoE by soft-merging expert weights per segment.

Zhong, Xia, Chen, Lewis. *Lory: Fully Differentiable Mixture-of-Experts for Autoregressive
Language Model Pre-training*, arXiv 2405.03133, §3.1 (Eq. 3) and Appendix A (Algorithm 1).

Causal segment routing (§3.1): a sequence of ``L`` tokens is split into ``N = L / T`` segments of
``T`` tokens (``T = moe_lory_segment_size``, paper 256). With ``h_x`` the input of the MoE FFN
(here: the output of the pre-MLP norm, the tensor ``TransformerLayer`` hands to its MLP; Algorithm
1 averages exactly that tensor, ``repr = mean(seg_x, dim=1)`` of the MoE FFN input ``x``)::

    h̄_{k-1} = (1/T) Σ_{x ∈ S_{k-1}} h_x,   e = Softmax(R(h̄_{k-1})),   θ̄ = Σ_i e_i θ_i      (Eq. 3)
    o_x = FFN(h_x; θ̄)  for every x ∈ S_k

Segment ``S_k`` (k ≥ 1) is processed by the FFN merged with the routing weights of the PREVIOUS
segment, so its output depends only on positions < its own tokens plus the token itself (causal).
The first segment uses its OWN mean with a stop-gradient on ``e`` (Algorithm 1:
``e[:, 0] = stop_grad(e_first)``) -- the paper's one non-causal exception: the output of a token
in segment 0 depends (through the forward value of the merge weights) on the later tokens of
segment 0. No gradient reaches the router from segment 0; the experts still get gradient from it.

Layer = merged SwiGLU (``num_moe_experts`` experts of width ``moe_ffn_hidden_size``) + an
always-on shared expert (``SharedExpertMLP``, width ``moe_shared_expert_intermediate_size``). No
auxiliary load-balancing loss and no z-loss (paper); no token dispatch, no expert parallelism (the
expert weights are ordinary data-parallel-replicated parameters).
``--moe-log-expert-load`` is a no-op for Lory (there is no token-to-expert load to record).

Memory: the merged weights of every segment (``B*N`` copies of a ``moe_ffn_hidden_size`` SwiGLU)
are never kept for backward. :class:`LoryMergedSwiGLU` saves only the FFN input, the routing
weights and the fc1 output, and re-merges the weights in backward, ``merge_chunk`` segments at a
time (the "activation checkpoint of the merge"); the FFN matmuls themselves are not recomputed.

Parameter layout (2D so that MuonH -- which only takes 2D matrices -- sees them):

* ``experts.linear_fc1.weight``: ``[E * 2F, H]`` = E stacked ``[2F, H]`` SwiGLU fc1 matrices,
  rows ``[gate (F); linear (F)]`` like the dense ``MLP`` (``torch.chunk(fc1_out, 2)``).
  ``.view(E, 2F, H)[i]`` is expert i; copying a dense ``linear_fc1.weight`` ([2F, H]) into every
  expert is ``w.view(E, 2F, H).copy_(dense[None])``.
* ``experts.linear_fc2.weight``: ``[E * H, F]`` = E stacked ``[H, F]`` fc2 matrices
  (``.view(E, H, F)[i]``).
* Both carry ``hyperball_head_split = (0, rows_per_expert)``: MuonH runs Newton-Schulz, the update
  normalization and the hyperball radius per expert matrix, as for the token MoE's grouped
  experts (one TE ``weight{i}`` = one ``[2F, H]`` / ``[H, F]`` matrix per expert).
* ``router.weight``: ``[E, H]``, created like ``Router.weight`` (fp32 at creation, ``init_method``,
  stored in ``params_dtype``, fp32 compute, ``use_muon = False`` under ``moe_router_skip_muon``).
"""

from contextlib import contextmanager
from dataclasses import dataclass
from typing import Optional

import torch
import torch.nn.functional as F

from megatron.core.transformer.module import MegatronModule
from megatron.core.transformer.transformer_config import TransformerConfig


# ---------------------------------------------------------------------------------------------
# Routing (Algorithm 1)
# ---------------------------------------------------------------------------------------------
def lory_segment_routing(
    hidden_states: torch.Tensor, router_weight: torch.Tensor, segment_size: int
) -> torch.Tensor:
    """Causal segment routing weights (Algorithm 1), fp32.

    Args:
        hidden_states: ``[S, B, H]`` MoE FFN input (Megatron layout), ``S % segment_size == 0``.
        router_weight: ``[E, H]`` routing network ``R`` (a linear layer, no bias).
        segment_size: ``T``.

    Returns:
        ``[B, N, E]`` fp32 (fp64 for fp64 input) merge weights: row ``k`` (k ≥ 1) = softmax(R(mean of segment k-1)),
        row 0 = stop_grad(softmax(R(mean of segment 0))).
    """
    S, B, H = hidden_states.shape
    if S % segment_size != 0:
        raise ValueError(
            f"Lory: sequence length {S} is not a multiple of the segment size {segment_size}"
        )
    n = S // segment_size
    # fp32 routing math (fp64 inputs, as in the CPU tests, stay fp64).
    acc = torch.float64 if hidden_states.dtype == torch.float64 else torch.float32
    # [N, T, B, H] -> mean over T: h̄ per (segment, sample).
    seg_mean = hidden_states.view(n, segment_size, B, H).mean(dim=1, dtype=acc)
    logits = F.linear(seg_mean, router_weight.to(acc))  # [N, B, E]
    probs = torch.softmax(logits, dim=-1)
    # Segment k uses segment k-1 (shift by one); segment 0 uses its own, without gradient.
    shifted = torch.cat([probs[:1].detach(), probs[:-1]], dim=0)  # [N, B, E]
    return shifted.transpose(0, 1)  # [B, N, E]


# ---------------------------------------------------------------------------------------------
# Inference: prompt routing (Appendix G.2, the paper's default for downstream tasks)
# ---------------------------------------------------------------------------------------------
# "During inference of downstream tasks, by default, we take the task input prompt as the input of
# the routers in each layer and make the routing decision once ... the rest generation can be run in
# a (merged) dense model." Per sample b: e_b = Softmax(R(mean of h over positions [0, P_b))), and the
# FFN merged with e_b processes EVERY position of the row (prompt, continuation and padding alike).
# Positions >= P_b never enter the mean, so neither the continuation nor right padding can change the
# routing. Only active inside ``lory_prompt_routing(...)`` (set by the offline bench scorer); training
# and every other caller keep the causal segment routing above.
_PROMPT_LENGTHS: Optional[torch.Tensor] = None


@contextmanager
def lory_prompt_routing(prompt_lengths):
    """Within the block every :class:`LoryMLP` uses prompt routing with per-row prompt lengths
    ``prompt_lengths`` (``[B]`` ints, the number of leading positions of each row that form the
    prompt). Restores the previous state on exit (also on an exception)."""
    global _PROMPT_LENGTHS
    prev = _PROMPT_LENGTHS
    _PROMPT_LENGTHS = torch.as_tensor(prompt_lengths, dtype=torch.long).reshape(-1)
    try:
        yield
    finally:
        _PROMPT_LENGTHS = prev


def lory_prompt_routing_active() -> bool:
    """True inside :func:`lory_prompt_routing`."""
    return _PROMPT_LENGTHS is not None


def lory_prompt_routing_weights(
    hidden_states: torch.Tensor, router_weight: torch.Tensor, prompt_lengths: torch.Tensor
) -> torch.Tensor:
    """``[B, E]`` merge weights from the mean of the first ``prompt_lengths[b]`` rows of sample b.

    Args:
        hidden_states: ``[S, B, H]`` MoE FFN input (any ``S``).
        router_weight: ``[E, H]``.
        prompt_lengths: ``[B]``; each in ``[1, S]``.
    """
    S, B, H = hidden_states.shape
    lens = prompt_lengths.to(device=hidden_states.device, dtype=torch.long)
    if lens.shape != (B,):
        raise ValueError(f"Lory prompt routing: {tuple(lens.shape)} prompt lengths for batch {B}")
    if bool((lens < 1).any()) or bool((lens > S).any()):
        raise ValueError(f"Lory prompt routing: prompt lengths {lens.tolist()} outside [1, {S}]")
    acc = torch.float64 if hidden_states.dtype == torch.float64 else torch.float32
    # Row by row, over exactly the prompt rows (contiguous copy): the reduction length and layout
    # depend only on the row's own prompt, not on the padded length S or the other rows of the batch,
    # so a request gets bitwise the same merge however it is padded or batched (a masked reduction
    # over S changed its fp32 summation order with S, and the bf16 cast of the merge weights
    # amplified that into ~0.03-nat score differences).
    w = router_weight.to(acc)
    out = []
    for b, n in enumerate(prompt_lengths.tolist()):
        mean = hidden_states[:n, b].contiguous().to(acc).sum(dim=0, keepdim=True) / n  # [1, H]
        out.append(torch.softmax(F.linear(mean, w), dim=-1))
    return torch.cat(out, dim=0)  # [B, E]


def segments_view(hidden_states: torch.Tensor, segment_size: int) -> torch.Tensor:
    """``[S, B, H]`` -> ``[B*N, T, H]`` (sample-major segments, matching ``[B, N, E]`` routing)."""
    S, B, H = hidden_states.shape
    n = S // segment_size
    return hidden_states.view(n, segment_size, B, H).permute(2, 0, 1, 3).reshape(B * n, -1, H)


def segments_unview(seg: torch.Tensor, seq_len: int, batch: int) -> torch.Tensor:
    """Inverse of :func:`segments_view`: ``[B*N, T, H]`` -> ``[S, B, H]``."""
    M, T, H = seg.shape
    n = M // batch
    return seg.view(batch, n, T, H).permute(1, 2, 0, 3).reshape(seq_len, batch, H)


# ---------------------------------------------------------------------------------------------
# Merged SwiGLU with the merge recomputed in backward
# ---------------------------------------------------------------------------------------------
def _up(t: torch.Tensor) -> torch.Tensor:
    """At least fp32 (bf16/fp16 -> fp32, fp32/fp64 unchanged) for the activation math."""
    return t if t.dtype in (torch.float32, torch.float64) else t.float()


def _swiglu(h1: torch.Tensor) -> torch.Tensor:
    g, u = torch.chunk(_up(h1), 2, dim=-1)
    return (F.silu(g) * u).to(h1.dtype)


def _swiglu_backward(grad_a: torch.Tensor, h1: torch.Tensor) -> torch.Tensor:
    g, u = torch.chunk(_up(h1), 2, dim=-1)
    ga = _up(grad_a)
    sig = torch.sigmoid(g)
    silu = g * sig
    grad_g = ga * u * (sig * (1.0 + g * (1.0 - sig)))
    grad_u = ga * silu
    return torch.cat([grad_g, grad_u], dim=-1).to(h1.dtype)


def _dot_rows(a: torch.Tensor, b: torch.Tensor, dtype, block: int = 1 << 20) -> torch.Tensor:
    """``a [m, K] @ b [E, K]^T`` with fp32 accumulation, returned in ``dtype`` (>= fp32).

    On CUDA a bf16/fp16 GEMM with an fp32 output (no rounding of the result, no fp32 copies of
    the weights); elsewhere fp32/fp64 math over column blocks of ``block`` (bounded memory).
    """
    if a.is_cuda and a.dtype in (torch.bfloat16, torch.float16) and dtype == torch.float32:
        try:
            return torch.mm(a, b.t(), out_dtype=torch.float32)
        except (TypeError, RuntimeError):
            pass
    out = torch.zeros(a.shape[0], b.shape[0], dtype=dtype, device=a.device)
    for k0 in range(0, a.shape[1], block):
        out += a[:, k0 : k0 + block].to(dtype) @ b[:, k0 : k0 + block].to(dtype).t()
    return out


def _accumulate(acc: Optional[torch.Tensor], pc: torch.Tensor, g: torch.Tensor) -> torch.Tensor:
    """``acc + pc^T @ g`` (first chunk: allocate with the GEMM itself)."""
    if acc is None:
        return pc.t() @ g
    return acc.addmm_(pc.t(), g)


class LoryMergedSwiGLU(torch.autograd.Function):
    """``y[m] = SwiGLU(x[m]; Σ_e p[m, e] W_e)`` for every segment ``m``.

    Forward and backward merge the expert weights ``merge_chunk`` segments at a time
    (``[mc, E] @ [E, rows*cols]``); only ``x``, ``p`` and the fc1 output are saved, so the merged
    weights never stay alive between forward and backward.

    Shapes: ``x [M, T, H]``, ``probs [M, E]`` (fp32 routing weights; cast to the weight dtype
    for the merge), ``w1 [E*2F, H]``, ``w2 [E*H, F]``. Returns ``[M, T, H]``.

    The routing gradient ``d probs[m, e] = <dW_merged[m], W_e>`` is accumulated and returned in
    the dtype of ``probs`` (fp32), over column blocks of the weights (bounded memory). Rounding it
    to bf16 would destroy the router signal when the experts are nearly identical (right after
    upcycling a dense FFN): the softmax backward subtracts the expert-common part and keeps only
    ``<dW, W_e - W̄>``, which is far below bf16 resolution of ``<dW, W_e>``.
    """

    @staticmethod
    def forward(ctx, x, probs, w1, w2, num_experts: int, merge_chunk: int):
        E = num_experts
        M, T, H = x.shape
        two_f = w1.shape[0] // E
        ffn = w2.shape[1]
        w1v = w1.view(E, two_f * H)
        w2v = w2.view(E, H * ffn)
        out = x.new_empty(M, T, H)
        h1_all = x.new_empty(M, T, two_f)
        for m0 in range(0, M, merge_chunk):
            m1 = min(M, m0 + merge_chunk)
            pc = probs[m0:m1].to(w1.dtype)
            w1c = (pc @ w1v).view(m1 - m0, two_f, H)
            h1 = h1_all[m0:m1]
            torch.bmm(x[m0:m1], w1c.transpose(1, 2), out=h1)  # [mc, T, 2F]
            del w1c
            w2c = (pc @ w2v).view(m1 - m0, H, ffn)
            torch.bmm(_swiglu(h1), w2c.transpose(1, 2), out=out[m0:m1])
            del w2c, h1
        ctx.save_for_backward(x, probs, w1, w2, h1_all)
        ctx.num_experts = E
        ctx.merge_chunk = merge_chunk
        return out

    @staticmethod
    def backward(ctx, grad_out):
        x, probs, w1, w2, h1_all = ctx.saved_tensors
        E, merge_chunk = ctx.num_experts, ctx.merge_chunk
        M, T, H = x.shape
        two_f = w1.shape[0] // E
        ffn = w2.shape[1]
        w1v = w1.view(E, two_f * H)
        w2v = w2.view(E, H * ffn)
        need_x, need_p, need_w1, need_w2 = ctx.needs_input_grad[:4]
        grad_out = grad_out.contiguous()
        gx = torch.empty_like(x) if need_x else None
        gp = torch.empty_like(probs) if need_p else None
        # Expert-weight grads accumulate over segment chunks (fp32 inside each GEMM, one rounding
        # to the parameter dtype per chunk). fc2's per-segment grads are consumed (and freed)
        # before fc1's merge is rebuilt, to keep the backward transient small.
        gw1 = gw2 = None
        for m0 in range(0, M, merge_chunk):
            m1 = min(M, m0 + merge_chunk)
            mc = m1 - m0
            pc = probs[m0:m1].to(w1.dtype)
            h1 = h1_all[m0:m1]
            go = grad_out[m0:m1]
            w2c = (pc @ w2v).view(mc, H, ffn)  # recomputed merge
            ga = torch.bmm(go, w2c)  # [mc, T, F]
            del w2c
            a = _swiglu(h1)  # [mc, T, F]
            gw2c = torch.bmm(go.transpose(1, 2), a).view(mc, H * ffn)  # [mc, H*F]
            del a
            if need_p:
                gp[m0:m1] = _dot_rows(gw2c, w2v, gp.dtype)
            if need_w2:
                gw2 = _accumulate(gw2, pc, gw2c)
            del gw2c
            gh1 = _swiglu_backward(ga, h1)  # [mc, T, 2F]
            del ga
            if need_x:
                w1c = (pc @ w1v).view(mc, two_f, H)  # recomputed merge
                torch.bmm(gh1, w1c, out=gx[m0:m1])
                del w1c
            gw1c = torch.bmm(gh1.transpose(1, 2), x[m0:m1]).view(mc, two_f * H)
            del gh1
            if need_p:
                gp[m0:m1] += _dot_rows(gw1c, w1v, gp.dtype)
            if need_w1:
                gw1 = _accumulate(gw1, pc, gw1c)
            del gw1c
        return (
            gx,
            gp,
            gw1.view_as(w1) if need_w1 else None,
            gw2.view_as(w2) if need_w2 else None,
            None,
            None,
        )


def lory_merged_swiglu(x, probs, w1, w2, num_experts: int, merge_chunk: int = 32):
    """Functional entry point of :class:`LoryMergedSwiGLU` (``probs`` kept in >= fp32)."""
    if probs.dtype not in (torch.float32, torch.float64):
        probs = probs.float()
    return LoryMergedSwiGLU.apply(x, probs, w1, w2, num_experts, merge_chunk)


def lory_merged_swiglu_reference(x, probs, w1, w2, num_experts: int):
    """Plain-autograd reference: a Python loop over segments, merge with ``einsum``."""
    E = num_experts
    two_f = w1.shape[0] // E
    H = w1.shape[1]
    ffn = w2.shape[1]
    w1s = w1.view(E, two_f, H)
    w2s = w2.view(E, H, ffn)
    probs = probs.to(w1.dtype)
    outs = []
    for m in range(x.shape[0]):
        w1m = torch.einsum('e,eoi->oi', probs[m], w1s)
        w2m = torch.einsum('e,eoi->oi', probs[m], w2s)
        outs.append(_swiglu(x[m] @ w1m.t()) @ w2m.t())
    return torch.stack(outs)


# ---------------------------------------------------------------------------------------------
# Modules
# ---------------------------------------------------------------------------------------------
class _Weight(torch.nn.Module):
    """Holds one stacked weight so that its name is ``<parent>.<attr>.weight``."""

    def __init__(self, weight: torch.nn.Parameter):
        super().__init__()
        self.weight = weight


class LoryRouter(torch.nn.Module):
    """Routing network ``R``: ``Linear(H -> E)``, no bias, fp32 compute (like ``Router.weight``)."""

    def __init__(self, config: TransformerConfig, device=None):
        super().__init__()
        self.weight = torch.nn.Parameter(
            torch.empty(
                (config.num_moe_experts, config.hidden_size), dtype=torch.float32, device=device
            )
        )
        if config.perform_initialization:
            config.init_method(self.weight)
        self.weight.data = self.weight.data.to(dtype=config.params_dtype)
        setattr(self.weight, 'sequence_parallel', config.sequence_parallel)
        if config.moe_router_skip_muon:
            setattr(self.weight, 'use_muon', False)


class LoryExperts(torch.nn.Module):
    """``E`` SwiGLU experts stored as two stacked 2D weights (see the module docstring)."""

    def __init__(self, config: TransformerConfig, device=None):
        super().__init__()
        E = config.num_moe_experts
        H = config.hidden_size
        ffn = config.moe_ffn_hidden_size
        self.num_experts = E
        w1 = torch.empty((E * 2 * ffn, H), dtype=config.params_dtype, device=device)
        w2 = torch.empty((E * H, ffn), dtype=config.params_dtype, device=device)
        if config.perform_initialization:
            # Per expert matrix (fan-in init reads shape[1] of the tensor it initializes), with the
            # same init methods as the dense / grouped MLP (fc1: init_method, fc2:
            # output_layer_init_method).
            for i in range(E):
                _init_slice(config.init_method, w1.view(E, 2 * ffn, H)[i])
                _init_slice(config.output_layer_init_method, w2.view(E, H, ffn)[i])
        w1 = torch.nn.Parameter(w1)
        w2 = torch.nn.Parameter(w2)
        # MuonH: Newton-Schulz, update norm and hyperball radius per expert matrix.
        setattr(w1, 'hyperball_head_split', (0, 2 * ffn))
        setattr(w2, 'hyperball_head_split', (0, H))
        self.linear_fc1 = _Weight(w1)
        self.linear_fc2 = _Weight(w2)


def _init_slice(init_method, view: torch.Tensor) -> None:
    """Run ``init_method`` in fp32 on a 2D view and copy it back (init methods may need fp32)."""
    tmp = torch.empty(view.shape, dtype=torch.float32, device=view.device)
    init_method(tmp)
    view.copy_(tmp)


@dataclass
class LoryMLPSubmodules:
    """Submodules of :class:`LoryMLP`: the shared-expert builder (``SharedExpertsBuilder``)."""

    shared_experts: Optional[object] = None


class LoryMLP(MegatronModule):
    """Lory MoE layer: segment-merged SwiGLU experts + shared expert (see the module docstring).

    Called by ``TransformerLayer`` like any MLP: ``forward(hidden_states [S, B, H],
    padding_mask=None) -> (output, None)``.
    """

    def __init__(
        self,
        config: TransformerConfig,
        submodules: Optional[LoryMLPSubmodules] = None,
        pg_collection=None,
        is_mtp_layer: bool = False,
        name: Optional[str] = None,
        hash_moe_layer_threshold: Optional[int] = None,
        merge_chunk: int = 32,
    ):
        super().__init__(config=config)
        assert not is_mtp_layer, "Lory does not support MTP layers"
        self.segment_size = config.moe_lory_segment_size
        self.num_experts = config.num_moe_experts
        self.merge_chunk = merge_chunk
        if pg_collection is not None:
            self.tp_group = pg_collection.tp
        if config.use_cpu_initialization or not torch.cuda.is_available():
            device = torch.device('cpu')
        else:
            device = torch.device('cuda', torch.cuda.current_device())
        self.router = LoryRouter(config, device=device)
        self.experts = LoryExperts(config, device=device)
        self.shared_experts = None
        if submodules is not None and submodules.shared_experts is not None:
            if config.moe_shared_expert_intermediate_size is None:
                raise ValueError("Lory: shared expert builder given without its size")
            self.shared_experts = submodules.shared_experts(
                config=config,
                pg_collection=pg_collection,
                gate=config.moe_shared_expert_gate,
                name=(name + ".shared_experts") if name is not None else None,
            )

    def estimate_flops(
        self,
        *,
        total_real_tokens_in_batch: float,
        seqlen_squared_sum_in_batch: float,
        include_backward: bool = False,
    ) -> float:
        """Merged FFN once per token + shared expert + merge per segment (``moe_flops``)."""
        from megatron.core.transformer.moe.moe_layer import moe_flops

        forward = moe_flops(self.config, total_real_tokens_in_batch)
        return (3 if include_backward else 1) * forward

    def routing_weights(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """``[B, N, E]`` fp32 merge weights of Algorithm 1."""
        return lory_segment_routing(hidden_states, self.router.weight, self.segment_size)

    def routed(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """The merged-expert branch only: ``[S, B, H] -> [S, B, H]``."""
        S, B, _ = hidden_states.shape
        if _PROMPT_LENGTHS is not None:  # inference prompt routing: one merge per row
            probs = lory_prompt_routing_weights(hidden_states, self.router.weight, _PROMPT_LENGTHS)
            # One row at a time (the whole row is one "segment"), so the merge GEMM and the FFN
            # GEMMs of a row do not depend on how many other rows share the batch.
            ys = [
                lory_merged_swiglu(
                    hidden_states[:, b].unsqueeze(0).contiguous(),  # [1, S, H]
                    probs[b : b + 1],
                    self.experts.linear_fc1.weight,
                    self.experts.linear_fc2.weight,
                    self.num_experts,
                    self.merge_chunk,
                )[0]
                for b in range(B)
            ]
            return torch.stack(ys, dim=1)  # [S, B, H]
        probs = self.routing_weights(hidden_states)  # [B, N, E]
        xs = segments_view(hidden_states, self.segment_size)  # [B*N, T, H]
        ys = lory_merged_swiglu(
            xs,
            probs.reshape(-1, self.num_experts),
            self.experts.linear_fc1.weight,
            self.experts.linear_fc2.weight,
            self.num_experts,
            self.merge_chunk,
        )
        return segments_unview(ys, S, B)

    def forward(self, hidden_states: torch.Tensor, padding_mask=None, **kwargs):
        """``padding_mask`` is ignored: Lory has no load-balancing statistics to mask, and padding
        rows of a segment enter its mean like any other row (paper: no masking)."""
        output = self.routed(hidden_states)
        if self.shared_experts is not None:
            output = output + self.shared_experts(hidden_states)
        return output, None
