# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""MuonH: Muon with Hyperball norm constraints.

Hyperball (Wen, Dang, Lyu, Ma, Liang. *Fantastic Pretraining Optimizers and Where to Find Them II:
Hyperball Optimization*, arXiv:2606.16899, Algorithm 1) wraps a base optimizer on every constrained
weight matrix ``W`` with a fixed Frobenius radius ``R = ||W_0||_F``::

    u      = base optimizer update            (here: Muon's Newton-Schulz orthogonalized momentum)
    W~     = W - lr * R * u / ||u||_F         (relative step of exactly lr * R in Frobenius norm)
    W_new  = R * W~ / ||W~||_F                (project back onto the sphere of radius R)

``lr`` is therefore a dimensionless relative step size and the weight norm never drifts.
Weight decay is not applied to constrained matrices: the fixed radius takes over its role.

This Megatron variant, :class:`TensorParallelMuonH`:

* reuses :class:`~megatron.core.optimizer.emerging_optimizers.TensorParallelMuon` unchanged for the
  orthogonalization, so all ``muon_*`` Newton-Schulz flags (coefficient type, number of steps, fp32
  matmul precision, SYRK, extra scale factor) and its tensor-parallel / GTP handling apply;
* treats attention weights per head when the optimizer factory tags them with
  ``hyperball_head_split = (dim, head_dim)``: every ``head_dim``-sized block of ``linear_qkv``
  (rows; and of ``linear_proj`` columns when ``muonh_split_proj_heads`` is set) gets its own
  Newton-Schulz, its own update normalization and its own fixed radius
  ``R_head = ||W_head,0||_F``. Every other matrix uses one radius for the whole matrix;
* leaves the routing of embeddings, norms, biases and other excluded parameters to the registry's
  scalar optimizer (AdamW by default) with the same learning rate and the configured weight decay.

The radii are kept in a side table rather than in ``self.state`` because torch_dist checkpointing
requires every per-parameter state tensor to match the parameter's shape, which a per-head radius
vector does not. They are (re)derived from the weights on first use. Since the projection pins
``||W||_F`` (per head) to ``R`` on every step, re-deriving them after a checkpoint restore gives
the original radii up to fp32 rounding.
Ported from Galvatron-LM (``megatron/core/optimizer/muonh.py``, 2026-11-30, a44ac0367) onto
upstream's :class:`TensorParallelMuon`. Only the per-parameter path is kept: Galvatron's batched
step (``--muonh-batch-matrices``) and ``--muonh-adam-lr-mult`` were not used by the recipe this
port reproduces (route_prev_01), so the library's ``OrthogonalizedOptimizer.step`` drives the
hooks below unchanged.
"""

import logging
from typing import Any, Dict, Optional, Tuple

import torch
from torch.optim.optimizer import ParamsT

from megatron.core.process_groups_config import resolve_gtp_remat_group
from megatron.core.utils import get_pg_rank, get_pg_size, log_single_rank

from .emerging_optimizers import TensorParallelMuon

logger = logging.getLogger(__name__)

class TensorParallelMuonH(TensorParallelMuon):
    """Muon + Hyperball (arXiv:2606.16899), tensor-parallel aware, per head for attention.

    Args:
        params: Iterable of parameters or param-group dicts. Every parameter must be a 2D matrix
            (the optimizer factory routes everything else to the scalar optimizer).
        split_heads: Honor ``hyperball_head_split`` tags on parameters (per-head Newton-Schulz,
            normalization and radius). When False every matrix is treated whole, including
            attention weights.
        eps: Lower clamp for the Frobenius norms that are divided by.
        **muon_kwargs: Passed to :class:`TensorParallelMuon` (lr, momentum, nesterov,
            coefficient_type, num_ns_steps, fp32_matmul_prec, pg_collection, ...). ``weight_decay``
            is accepted for interface parity but never applied to the constrained matrices;
            ``tp_mode`` must be ``"duplicated"`` so Newton-Schulz and the Frobenius norms both see
            the whole matrix.
    """

    def __init__(
        self,
        params: ParamsT,
        split_heads: bool = True,
        eps: float = 1e-8,
        **muon_kwargs: Any,
    ) -> None:
        super().__init__(params, **muon_kwargs)
        if self.tp_mode != "duplicated":
            raise ValueError(
                f"MuonH requires tp_mode='duplicated' (got {self.tp_mode!r}): the hyperball "
                "normalization and projection are defined on the whole matrix (or whole head), "
                "which only the duplicated Newton-Schulz path reconstructs on every rank."
            )
        if eps <= 0:
            raise ValueError(f"eps must be positive, got {eps}")
        self.hyperball_split_heads = split_heads
        self.hyperball_eps = eps
        # Keyed by parameter (identity hash, like torch.optim's ``state``). Not part of ``state``
        # on purpose: see the module docstring.
        self._hyperball_radius: Dict[torch.Tensor, torch.Tensor] = {}
        self._dim0_head_index_cache: Dict[torch.Tensor, Tuple[torch.Tensor, int]] = {}
        self._warned_weight_decay = False
        self._logged_radius_init = False

    # ------------------------------------------------------------------ public helpers

    def get_hyperball_radius(self, p: torch.Tensor) -> Optional[torch.Tensor]:
        """Radius vector for ``p`` (``[num_heads]`` or ``[1]``), or None before the first step."""
        return self._hyperball_radius.get(p)

    # ------------------------------------------------------------------ weight decay

    def _apply_weight_decay_inplace(
        self, p: torch.Tensor, grad: torch.Tensor, lr: float, weight_decay: float
    ) -> None:
        """Hyperball replaces weight decay: never decay the constrained matrices."""
        if weight_decay != 0.0 and not self._warned_weight_decay:
            self._warned_weight_decay = True
            log_single_rank(
                logger,
                logging.INFO,
                f"MuonH: weight decay {weight_decay} is not applied to hyperball-constrained "
                "matrices; the fixed Frobenius radius replaces it (arXiv:2606.16899).",
            )

    # ------------------------------------------------------------------ layout helpers

    def _head_split(self, p: torch.Tensor) -> Optional[Tuple[int, int]]:
        """``(dim, head_dim)`` for per-head treatment of ``p``, or None for whole-matrix."""
        if not self.hyperball_split_heads:
            return None
        split = getattr(p, "hyperball_head_split", None)
        if split is None:
            return None
        dim, head_dim = split
        if p.dim() != 2 or dim not in (0, 1) or head_dim <= 0:
            raise ValueError(
                f"Invalid hyperball_head_split={split!r} for a parameter of shape "
                f"{tuple(p.shape)}; expected (dim in {{0, 1}}, head_dim > 0) on a 2D weight."
            )
        if dim == 1 and p.size(1) % head_dim != 0:
            raise ValueError(
                f"hyperball_head_split={split!r}: {p.size(1)} columns are not a multiple of "
                f"head_dim={head_dim}."
            )
        return dim, head_dim

    def _tp_group_for(self, p: torch.Tensor):
        if not self.pg_collection:
            return None
        return (
            self.pg_collection.expt_tp if getattr(p, "expert_tp", False) else self.pg_collection.tp
        )

    @staticmethod
    def _tp_partition_dim(p: torch.Tensor) -> Optional[int]:
        dim = getattr(p, "partition_dim", None)
        return None if dim in (None, -1) else dim

    def _gtp_info(self, p: torch.Tensor):
        """``(group, size, rank, pad_length)`` if ``p`` is GTP-row-sharded; else ``(None,1,0,0)``.

        Mirrors the detection in ``TensorParallelMuon.scaled_orthogonalize_fn_with_gtp_remat``.
        """
        is_expert = getattr(p, "expert_tp", False)
        group = (
            resolve_gtp_remat_group(self.pg_collection, is_expert) if self.pg_collection else None
        )
        active = (
            group is not None
            and get_pg_size(group) > 1
            and getattr(p, "is_gtp_weight_remat", False)
        )
        if not active:
            return None, 1, 0, 0
        return group, get_pg_size(group), get_pg_rank(group), getattr(p, "pad_length", 0)

    def _dim0_head_index(
        self, p: torch.Tensor, head_dim: int, gtp_size: int, gtp_rank: int, pad_length: int
    ) -> Tuple[torch.Tensor, int]:
        """Head id of every local row of a row-head-split (dim 0) parameter, and the head count.

        Rows of a GTP-sharded weight are a contiguous slice of the padded full matrix; padding rows
        map to the extra bucket ``num_heads`` so callers can drop them.
        """
        cached = self._dim0_head_index_cache.get(p)
        if cached is not None:
            return cached
        local_rows = p.size(0)
        real_rows = local_rows * gtp_size - pad_length
        if real_rows % head_dim != 0:
            raise ValueError(
                f"hyperball_head_split head_dim={head_dim} does not divide the {real_rows} rows "
                f"of a parameter with local shape {tuple(p.shape)}."
            )
        num_heads = real_rows // head_dim
        global_row = torch.arange(local_rows, device=p.device) + gtp_rank * local_rows
        head_index = torch.div(global_row, head_dim, rounding_mode="floor").clamp_max_(num_heads)
        self._dim0_head_index_cache[p] = (head_index, num_heads)
        return head_index, num_heads

    # ------------------------------------------------------------------ norms

    def _sq_norms(self, p: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        """Squared Frobenius norms of ``t`` (laid out like ``p``): ``[num_heads]`` or ``[1]``.

        Reduced over the tensor-parallel and GTP groups that shard ``p`` so every rank sees the
        norm of the whole matrix / whole head. Heads of attention weights are rank-local under
        tensor parallelism (column-parallel qkv holds whole query groups per rank, row-parallel
        proj holds whole heads per rank), so only whole-matrix norms need the TP reduction.
        """
        t = t.float()
        gtp_group, gtp_size, gtp_rank, pad_length = self._gtp_info(p)
        split = self._head_split(p)
        if split is None:
            sq = (t * t).sum().reshape(1)
            tp_group = self._tp_group_for(p)
            if (
                self._tp_partition_dim(p) is not None
                and tp_group is not None
                and get_pg_size(tp_group) > 1
            ):
                torch.distributed.all_reduce(sq, group=tp_group)
        else:
            dim, head_dim = split
            if dim == 1:
                sq = (t * t).sum(dim=0).reshape(-1, head_dim).sum(dim=1)
            else:
                head_index, num_heads = self._dim0_head_index(
                    p, head_dim, gtp_size, gtp_rank, pad_length
                )
                row_sq = (t * t).sum(dim=1)
                sq = torch.zeros(num_heads + 1, dtype=row_sq.dtype, device=row_sq.device)
                sq.index_add_(0, head_index, row_sq)
                sq = sq[:num_heads]
        if gtp_group is not None:
            torch.distributed.all_reduce(sq, group=gtp_group)
        return sq

    def _scale_heads_(self, p: torch.Tensor, t: torch.Tensor, scale: torch.Tensor) -> None:
        """In-place ``t *= scale`` with one factor per head (or one for the whole matrix)."""
        split = self._head_split(p)
        if split is None:
            t.mul_(scale.to(t.dtype))
            return
        dim, head_dim = split
        scale = scale.to(t.dtype)
        if dim == 1:
            t.view(t.size(0), -1, head_dim).mul_(scale.view(1, -1, 1))
        else:
            _, gtp_size, gtp_rank, pad_length = self._gtp_info(p)
            head_index, _ = self._dim0_head_index(p, head_dim, gtp_size, gtp_rank, pad_length)
            # Padding rows (bucket num_heads) are zero; scale them by 1 to keep them zero.
            scale_with_pad = torch.cat([scale, scale.new_ones(1)])
            t.mul_(scale_with_pad[head_index].view(-1, 1))

    def _radius(self, p: torch.Tensor) -> torch.Tensor:
        """Fixed radius of ``p``, derived from the current weights the first time it is needed."""
        radius = self._hyperball_radius.get(p)
        if radius is None:
            radius = self._sq_norms(p, p).sqrt_()
            if not bool(torch.all(radius > 0)):
                raise ValueError(
                    "MuonH requires every hyperball-constrained matrix (or attention head) to "
                    f"have a non-zero Frobenius norm; found a zero-norm block in a parameter of "
                    f"shape {tuple(p.shape)}."
                )
            self._hyperball_radius[p] = radius
            if not self._logged_radius_init:
                self._logged_radius_init = True
                params = [q for g in self.param_groups for q in g["params"]]
                n_heads = sum(self._head_split(q) is not None for q in params)
                # WARNING, not INFO: training runs filter INFO, and this one line is the evidence
                # in the log that MuonH (and its per-head split) is active.
                log_single_rank(
                    logger,
                    logging.WARNING,
                    f"MuonH active: hyperball radii initialized from the current weights "
                    f"(R = ||W||_F per matrix, per head for tagged attention weights); this "
                    f"optimizer holds {len(params)} matrices, {n_heads} split per head.",
                )
        return radius

    # ------------------------------------------------------------------ Muon hooks

    def orthogonalize(self, p: torch.Tensor, grad: torch.Tensor, **kwargs: Any) -> torch.Tensor:
        """Newton-Schulz per head for tagged attention weights, else Muon's whole-matrix path."""
        split = self._head_split(p)
        if split is None:
            return super().orthogonalize(p, grad, **kwargs)
        dim, head_dim = split
        tp_group = self._tp_group_for(p)
        gtp_group, gtp_size, gtp_rank, pad_length = self._gtp_info(p)
        if gtp_group is None:
            return self._orthogonalize_heads(grad, dim, head_dim, tp_group)
        # GTP shards rows, which can cut a head: gather the whole matrix (duplicated mode), run the
        # per-head Newton-Schulz, and hand back this rank's row shard -- the same scheme
        # TensorParallelMuon uses for split-QKV.
        gathered = self._all_gather_tensor(grad, gtp_group, 0)
        result = self._orthogonalize_heads(
            self._strip_pad(gathered, pad_length), dim, head_dim, tp_group
        )
        result = self._restore_pad(result, pad_length)
        shard_rows = result.size(0) // gtp_size
        return result[gtp_rank * shard_rows : (gtp_rank + 1) * shard_rows].contiguous()

    def _orthogonalize_heads(
        self, grad: torch.Tensor, dim: int, head_dim: int, tp_group
    ) -> torch.Tensor:
        """Batched Newton-Schulz over the heads of ``grad`` through Muon's scaled_orthogonalize_fn.

        Heads are rank-local under tensor parallelism, so ``partition_dim=None`` (no collective).
        """
        if dim == 0:
            heads = grad.reshape(-1, head_dim, grad.size(1))  # [H, head_dim, in]
        else:
            heads = grad.reshape(grad.size(0), -1, head_dim).transpose(0, 1).contiguous()
            # [H, out, head_dim]
        orth = self.scaled_orthogonalize_fn(heads, tp_group, None)
        if dim == 0:
            return orth.reshape(grad.shape)
        return orth.transpose(0, 1).reshape(grad.shape)

    def pre_weight_update_fn_inplace(self, p: torch.Tensor, update: torch.Tensor) -> None:
        """Rescale ``update`` to norm ``R`` per head, so ``p -= lr * update`` moves ``lr * R``."""
        radius = self._radius(p)  # from the not-yet-updated weights on first use
        update_norm = self._sq_norms(p, update).sqrt_().clamp_min_(self.hyperball_eps)
        self._scale_heads_(p, update, radius / update_norm)

    def post_weight_update_fn_inplace(self, p: torch.Tensor) -> None:
        """Project back onto the sphere: ``p <- R * p / ||p||_F`` (per head)."""
        radius = self._hyperball_radius[p]
        p_norm = self._sq_norms(p, p).sqrt_().clamp_min_(self.hyperball_eps)
        self._scale_heads_(p, p, radius / p_norm)
