# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""CPU AdamW for Engram tables kept in host memory (``EngramConfig.host_tables``).

The tables are not model parameters, so the GPU optimizers never see them. This optimizer
joins the :class:`ChainedOptimizer` as one more child: it adds its gradient norm to the total,
clips with the total norm, and steps a fused CPU AdamW over the FP32 main copies, then rounds
them into the BF16 tables. The updates are the ones the GPU tables get with their optimizer
state offloaded to the CPU (``--engram-offload-optimizer-state``).
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Dict, Iterable, Iterator, List, Optional, Tuple

import torch

from ..optimizer_param_scheduler import ParamGroupOverride
from .optimizer import MegatronOptimizer
from .optimizer_config import OptimizerConfig, ParamKey

if TYPE_CHECKING:
    from megatron.core.models.engram.host_table import HostTableShard


class _HostParameters:
    """Stands in for a model chunk so ``_get_param_groups`` groups the host main copies."""

    def __init__(self, named_parameters: List[Tuple[str, torch.nn.Parameter]]):
        self._named_parameters = named_parameters

    def named_parameters(self) -> Iterator[Tuple[str, torch.nn.Parameter]]:
        """The (name, main copy) pairs, named like the table weights."""
        return iter(self._named_parameters)


def _host_table_modules(model_chunks: Iterable[torch.nn.Module]):
    for model_chunk in model_chunks:
        for name, module in model_chunk.named_modules():
            shard = getattr(module, "host_table_shard", None)
            if shard is not None and shard.trainable:
                yield f"{name}.weight", module


def has_host_tables(model_chunks: Iterable[torch.nn.Module]) -> bool:
    """Whether the model has trainable Engram host tables on this rank."""
    return next(_host_table_modules(model_chunks), None) is not None


class HostTableOptimizer(MegatronOptimizer):
    """Fused CPU AdamW over the FP32 main copies of Engram host tables."""

    # The host gradients are not ``.grad`` tensors of ``get_parameters()``: the chained
    # optimizer must ask this child for its own norm.
    requires_individual_grad_stats = True

    def __init__(
        self,
        optimizer: torch.optim.Optimizer,
        config: OptimizerConfig,
        shards: List[Tuple[str, "HostTableShard"]],
        masters: List[torch.nn.Parameter],
        grad_stats_group: Optional[torch.distributed.ProcessGroup],
    ):
        super().__init__(optimizer, config)
        self.is_stub_optimizer = False
        self.shards = shards
        self.masters = masters
        self.grad_stats_parallel_group = grad_stats_group

    def get_parameters(self) -> List[torch.nn.Parameter]:
        """None: the host main copies must not reach GPU-side gradient utilities."""
        return []

    def get_dsa_split_parameters(self):
        return [], []

    def has_grad_norm_group(self, grad_norm_group: str) -> bool:
        return False

    def prepare_grads(self) -> bool:
        return False

    @torch.no_grad()
    def get_grad_norm(self) -> float:
        """L2 norm of the host gradients over the EP ranks."""
        sum_of_squares = torch.zeros((), dtype=torch.float64)
        for _, shard in self.shards:
            sum_of_squares += shard.grad_sum_of_squares()
        sum_of_squares = sum_of_squares.to(torch.cuda.current_device())
        torch.distributed.all_reduce(sum_of_squares, group=self.grad_stats_parallel_group)
        # A Python float, as get_grad_norm_fp32 returns: a tensor here would switch the
        # chained optimizer's clipping of every member to the tensor-coefficient kernel.
        return sum_of_squares.sqrt().item()

    @torch.no_grad()
    def clip_with_total_norm(self, total_norm, max_norm: float) -> None:
        """Scale the host gradients as ``clip_grad_by_total_norm_fp32`` scales the others."""
        if isinstance(total_norm, torch.Tensor) and total_norm.dtype == torch.float64:
            coefficient = torch.full_like(total_norm, max_norm) / (total_norm + 1.0e-6)
            factor = coefficient.clamp_max_(1.0).to(torch.float32)
        else:
            factor = max_norm / (total_norm + 1.0e-6)
            if factor >= 1.0:
                return
        for _, shard in self.shards:
            shard.scale_grad_(factor)

    def count_zeros(self) -> float:
        zeros = sum(shard.count_grad_zeros() for _, shard in self.shards)
        total = torch.tensor([zeros], dtype=torch.float, device=torch.cuda.current_device())
        torch.distributed.all_reduce(total, group=self.grad_stats_parallel_group)
        return total.item()

    @torch.no_grad()
    def step_with_ready_grads(self) -> bool:
        """One AdamW update of the main copies, rounded into the tables."""
        for master, (_, shard) in zip(self.masters, self.shards):
            master.grad = shard.grad
        self.optimizer.step()
        for master, (_, shard) in zip(self.masters, self.shards):
            master.grad = None
            shard.round_master_to_weight_()
        return True

    def step(self):
        raise NotImplementedError(
            "HostTableOptimizer runs as a member of a ChainedOptimizer, which drives its step."
        )

    def zero_grad(self, set_to_none: bool = True):
        for _, shard in self.shards:
            shard.zero_grad_()

    def get_loss_scale(self) -> torch.Tensor:
        return torch.tensor([1.0], dtype=torch.float32, device=torch.cuda.current_device())

    def reload_model_params(self, state_dict=None):
        raise NotImplementedError("Engram host-table checkpointing is not implemented yet.")

    def state_dict(self):
        raise NotImplementedError("Engram host-table checkpointing is not implemented yet.")

    def load_state_dict(self, state_dict):
        raise NotImplementedError("Engram host-table checkpointing is not implemented yet.")

    def sharded_state_dict(self, model_sharded_state_dict, is_loading=False, metadata=None):
        raise NotImplementedError("Engram host-table checkpointing is not implemented yet.")

    def offload_to_cpu(self):
        """Nothing to move: the state is already in host memory."""

    def restore_from_cpu(self):
        """Nothing to move: the state stays in host memory."""


def build_host_table_optimizer(
    config: OptimizerConfig,
    model_chunks: List[torch.nn.Module],
    config_overrides: Optional[Dict[ParamKey, ParamGroupOverride]],
    process_group: Optional[torch.distributed.ProcessGroup] = None,
) -> Optional[HostTableOptimizer]:
    """Build the optimizer of the model's Engram host tables, or None if it has none."""
    from . import _get_param_groups  # The package imports this module.

    found = list(_host_table_modules(model_chunks))
    if not found:
        return None
    if config.optimizer != "adam" or not config.decoupled_weight_decay:
        raise ValueError(
            "Engram host tables (--engram-host-tables) are updated with AdamW: use "
            "--optimizer adam with decoupled weight decay."
        )

    named_parameters, shards, masters = [], [], []
    for name, module in found:
        shard = module.host_table_shard
        # Aliases the shard's main copy, so the CPU AdamW updates it in place. The attributes
        # are the GPU table weight's, so the same overrides (Engram LR and weight decay) match.
        master = torch.nn.Parameter(shard.master, requires_grad=True)
        master.allreduce = False
        master.is_engram_embedding = True
        master.is_embedding_or_output_parameter = True
        if module.config.sequence_parallel:
            master.sequence_parallel = True
        named_parameters.append((name, master))
        shards.append((name, shard))
        masters.append(master)

    param_groups = _get_param_groups(
        [_HostParameters(named_parameters)], config, config_overrides, process_group
    )
    inner = torch.optim.AdamW(
        param_groups,
        lr=config.lr,
        betas=(config.adam_beta1, config.adam_beta2),
        eps=config.adam_eps,
        weight_decay=config.weight_decay,
        fused=True,
    )
    # Each EP rank owns distinct rows; TP and expert-DP replicas are excluded by validation.
    return HostTableOptimizer(inner, config, shards, masters, found[0][1].ep_group)
