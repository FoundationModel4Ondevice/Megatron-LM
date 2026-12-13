# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""CPU AdamW for Engram tables kept in host memory (``EngramConfig.host_tables``).

The tables are not model parameters, so the GPU optimizers never see them. This optimizer
joins the :class:`ChainedOptimizer` as one more child: it adds its gradient norm to the total,
clips with the total norm, and steps a fused CPU AdamW over the FP32 main copies, then rounds
them into the BF16 tables. The updates are the ones the GPU tables get with their optimizer
state offloaded to the CPU (``--engram-offload-optimizer-state``).
"""

from __future__ import annotations

import contextlib
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Dict, Iterable, Iterator, List, Optional, Tuple

import torch

from ..dist_checkpointing.dict_utils import nested_values
from ..dist_checkpointing.mapping import ShardedTensor
from ..optimizer_param_scheduler import ParamGroupOverride
from .cpu_offloading.hybrid_optimizer import default_cpu_optimizer_num_threads
from .optimizer import MegatronOptimizer
from .optimizer_config import OptimizerConfig, ParamKey

if TYPE_CHECKING:
    from megatron.core.models.engram.host_table import HostTableShard


_STATE_KEYS = ("param", "exp_avg", "exp_avg_sq")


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


@dataclass(frozen=True)
class AdamWStep:
    """The hyperparameters of one AdamW step, fixed when the step is accepted."""

    lr: float
    beta1: float
    beta2: float
    eps: float
    weight_decay: float
    step: float
    flush_subnormals: bool = False


@torch.no_grad()
def adamw_rows_(shard, exp_avg, exp_avg_sq, rows, hp: AdamWStep, keep=None) -> None:
    """Apply one AdamW step to some rows of a host table shard.

    ``rows`` is a ``slice`` (views, updated in place) or an index tensor of unique rows (copies,
    written back). The fused kernel is elementwise, so any split of the rows gives the dense
    step bit for bit when a row is a whole number of SIMD vectors (see the overlap rule on
    ``head_dim``). Then the rows' weight is rounded from the main copy and their gradient,
    consumed, is zeroed. The caller holds the shard's lock.

    ``keep`` (with a slice): rows inside it, already updated, that must not change. One kernel
    call over the whole slice is far cheaper than one per run of the other rows; the kept
    rows' main copy and moments are restored afterwards; their weight is rewritten with the
    same bytes (a gather reading it sees no change; writing the other rows by index instead
    costs 15% more). Their gradient, which the next step may be adding to, is never written:
    the other rows' gradient is zeroed by index. The kernel's reads of the kept rows' gradient
    feed only the discarded results.
    """
    tensors = (shard.master, shard.grad, exp_avg, exp_avg_sq)
    if isinstance(rows, slice):
        master, grad, avg, avg_sq = (tensor[rows] for tensor in tensors)
        if keep is not None:
            kept = [tensor.index_select(0, keep) for tensor in (shard.master, exp_avg, exp_avg_sq)]
    else:
        master, grad, avg, avg_sq = (tensor.index_select(0, rows) for tensor in tensors)
    torch._fused_adamw_(
        [master],
        [grad],
        [avg],
        [avg_sq],
        [],
        [torch.tensor(float(hp.step))],
        amsgrad=False,
        lr=hp.lr,
        beta1=hp.beta1,
        beta2=hp.beta2,
        weight_decay=hp.weight_decay,
        eps=hp.eps,
        maximize=False,
    )
    if hp.flush_subnormals:
        tiny = torch.finfo(torch.float32).tiny
        for moment in (avg, avg_sq):
            moment.masked_fill_(moment.abs() < tiny, 0.0)
    if isinstance(rows, slice):
        if keep is None:
            shard.weight[rows].copy_(master)
            grad.zero_()
        else:
            for target, source in zip((shard.master, exp_avg, exp_avg_sq), kept):
                target.index_copy_(0, keep, source)
            consumed = torch.ones(grad.shape[0], dtype=torch.bool)
            consumed[keep - rows.start] = False
            shard.weight[rows].copy_(master)
            grad.index_fill_(0, consumed.nonzero().squeeze(1), 0.0)
    else:
        for target, source in zip((shard.master, exp_avg, exp_avg_sq), (master, avg, avg_sq)):
            target.index_copy_(0, rows, source)
        shard.weight.index_copy_(0, rows, master.to(shard.weight.dtype))
        shard.grad.index_fill_(0, rows, 0.0)


# An idle first moment decays from FP32's smallest normal to its smallest subnormal in about 150
# steps (beta1 0.9) and then stays there; flushing every 100 steps bounds the time it spends as a
# subnormal.
_FLUSH_EVERY = 100
_FLUSH_CHUNK = 1 << 20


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
        # torchrun leaves each rank one thread; the hybrid device optimizer's rule applies.
        self.cpu_num_threads = config.optimizer_cpu_num_threads or (
            default_cpu_optimizer_num_threads()
        )
        for _, shard in shards:
            # The row passes in the forward, backward and DDP run with the same budget.
            shard.cpu_num_threads = self.cpu_num_threads
        # The update runs behind the next step when every shard supports it (see host_workers).
        self.deferred = bool(shards) and all(shard.pending is not None for _, shard in shards)
        from ..models.engram import host_workers

        if any(shard.async_accumulate for _, shard in shards):
            host_workers._ACCUMULATOR.reset()  # see the update worker's reset below
        if self.deferred:

            # The worker is per process: an in-process restart must not inherit its error, job
            # or thread (whose thread count was fixed at start).
            host_workers._UPDATE_WORKER.reset()
            host_workers._UPDATE_WORKER.num_threads = self.cpu_num_threads
        # Set when a checkpoint gave the state without its step (see adopt_chain_step).
        self._step_pending = False

    @contextlib.contextmanager
    def _cpu_threads(self):
        previous = torch.get_num_threads()
        if self.cpu_num_threads is not None:
            torch.set_num_threads(self.cpu_num_threads)
        try:
            yield
        finally:
            torch.set_num_threads(previous)

    def _flush_subnormal_moments(self) -> None:
        # Moments of rows idle for hundreds of steps decay into subnormals and then stay at the
        # smallest one, which slows the CPU AdamW several times over. Setting them to zero
        # changes those rows' update by under 1e-30. Done here rather than with
        # torch.set_flush_denormal, which reaches only the calling thread, so the result would
        # depend on how the kernel splits the work over threads.
        # Only subnormals (below FP32's smallest normal), whatever the betas: zeroing a second
        # moment while its first moment is kept would blow up that row's update. At the default
        # eps the change is below FP32 resolution of the update.
        threshold = torch.finfo(torch.float32).tiny
        with self._cpu_threads():
            for master in self.masters:
                state = self.optimizer.state[master]
                for key in ("exp_avg", "exp_avg_sq"):
                    for chunk in state[key].view(-1).split(_FLUSH_CHUNK):
                        chunk.masked_fill_(chunk.abs() < threshold, 0.0)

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
            if not factor < 1.0:  # also a NaN norm, as clip_grad_by_total_norm_fp32
                return
        for _, shard in self.shards:
            shard.scale_grad_(factor)

    def count_zeros(self) -> float:
        zeros = sum(shard.count_grad_zeros() for _, shard in self.shards)
        total = torch.tensor([zeros], dtype=torch.float, device=torch.cuda.current_device())
        torch.distributed.all_reduce(total, group=self.grad_stats_parallel_group)
        return total.item()

    def _wait_for_update(self, reason: str) -> None:
        for _, shard in self.shards[:1]:  # one job covers every shard
            shard.wait_for_update(reason)

    @torch.no_grad()
    def step_with_ready_grads(self) -> bool:
        """One AdamW update of the main copies, rounded into the tables."""
        if self.deferred:
            return self._accept_deferred()
        with self._cpu_threads():
            for master, (_, shard) in zip(self.masters, self.shards):
                shard.write_back_grad_()
                master.grad = shard.grad
            self.optimizer.step()
            for master, (_, shard) in zip(self.masters, self.shards):
                master.grad = None
                shard.round_master_to_weight_()
            if self._current_step() % _FLUSH_EVERY == 0:
                self._flush_subnormal_moments()
        return True

    def _accept_deferred(self) -> bool:
        """Fix this step's update and hand it to the worker, which runs it behind the next step.

        Each row gets the AdamW step it would get here, with the hyperparameters of now: a
        scheduler changing them after ``step()`` reaches the next step only.
        """
        from ..models.engram import host_workers

        self._wait_for_update("the next optimizer step")
        step = self._current_step() + 1
        shard_of = {id(master): shard for master, (_, shard) in zip(self.masters, self.shards)}
        with self._cpu_threads():
            for group in self.optimizer.param_groups:
                beta1, beta2 = group["betas"]
                hp = AdamWStep(
                    lr=float(group["lr"]),
                    beta1=float(beta1),
                    beta2=float(beta2),
                    eps=float(group["eps"]),
                    weight_decay=float(group["weight_decay"]),
                    step=float(step),
                    flush_subnormals=step % _FLUSH_EVERY == 0,
                )
                for master in group["params"]:
                    shard = shard_of[id(master)]
                    shard.write_back_grad_()
                    state = self.optimizer.state[master]
                    state["step"] += 1
                    shard.begin_update_(state["exp_avg"], state["exp_avg_sq"], hp)
        host_workers._UPDATE_WORKER.start(
            host_workers.UpdateJob([shard for _, shard in self.shards], step)
        )
        return True

    def _current_step(self) -> int:
        steps = {
            int(self.optimizer.state[m]["step"]) for m in self.masters if self.optimizer.state[m]
        }
        assert len(steps) <= 1, f"host table AdamW steps differ: {steps}"
        return steps.pop() if steps else 0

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
        """Set the main copies from the tables (a checkpoint loaded without optimizer state)."""
        self._wait_for_update("reloading the main copies")
        for _, shard in self.shards:
            shard.refresh_master_()

    def state_dict(self):
        raise ValueError(
            "Engram host tables are saved only with dist-ckpt in the fully_reshardable format "
            "(--ckpt-format torch_dist --dist-ckpt-optim-fully-reshardable)."
        )

    def _state_tensors(self, master, shard, is_loading: bool) -> Dict[str, torch.Tensor]:
        state = self.optimizer.state[master]
        if is_loading:
            # A separate target for the main copy only: loading the model state also writes
            # the main copy (from the BF16 weight) and would overwrite an FP32 main copy loaded
            # in place. The moments load in place. The target holds the current state, which a
            # key skipped by a non-strict load then keeps.
            return {
                "param": shard.master.clone(),
                "exp_avg": state["exp_avg"],
                "exp_avg_sq": state["exp_avg_sq"],
            }
        return {
            "param": shard.master,
            "exp_avg": state["exp_avg"],
            "exp_avg_sq": state["exp_avg_sq"],
        }

    def sharded_state_dict(self, model_sharded_state_dict, is_loading=False, metadata=None):
        """The FP32 main copies and moments, under the keys DistributedOptimizer gives them.

        In the ``fully_reshardable`` format the distributed optimizer saves the state of a
        parameter as ``optimizer.state.{param,exp_avg,exp_avg_sq}.<parameter key>`` with the
        parameter's global shape. The same keys here let a checkpoint of GPU tables resume
        with host tables. The step is kept with the param groups in the common state.
        """
        self._wait_for_update("saving or loading the optimizer state")
        sharding_type = (metadata or {}).get("distrib_optim_sharding_type")
        if sharding_type != "fully_reshardable":
            raise ValueError(
                "Engram host tables are saved only in the fully_reshardable distributed-optimizer "
                f"format (--dist-ckpt-optim-fully-reshardable); got {sharding_type!r}."
            )
        model_tensors = {
            id(value.data): value
            for value in nested_values(model_sharded_state_dict)
            if isinstance(value, ShardedTensor)
        }
        state = {}
        for master, (name, shard) in zip(self.masters, self.shards):
            model_tensor = model_tensors[id(shard.weight)]
            state[name] = {
                key: replace(
                    model_tensor,
                    key=f"optimizer.state.{key}.{model_tensor.key}",
                    data=tensor,
                    dtype=tensor.dtype,
                )
                for key, tensor in self._state_tensors(master, shard, is_loading).items()
            }
        # Torch AdamW counts per parameter. The live groups carry no step: a plain torch dense
        # member keeps the step it loaded in its groups and never advances it, so a host step
        # there would split the chained optimizer's common step. Only the saved groups carry it.
        step = self._current_step()
        param_groups = [
            {**{key: value for key, value in group.items() if key != "params"}, "step": step}
            for group in self.optimizer.param_groups
        ]
        return {"host_table_state": state, "host_table_param_groups": param_groups}

    def load_state_dict(self, state_dict):
        """Load what sharded_state_dict saved, or the matching state of GPU tables."""
        self._wait_for_update("loading the optimizer state")
        param_groups = state_dict.get("host_table_param_groups")
        step = None
        if param_groups is not None:
            steps = {group["step"] for group in param_groups if "step" in group}
            assert len(steps) <= 1, f"host table param groups disagree on the step: {steps}"
            step = steps.pop() if steps else None
        for master, (name, shard) in zip(self.masters, self.shards):
            loaded = state_dict["host_table_state"][name]
            for key in _STATE_KEYS:
                if tuple(loaded[key].shape) != tuple(shard.master.shape):
                    raise ValueError(
                        f"Engram host table {name}: {key} has shape {tuple(loaded[key].shape)}, "
                        f"expected {tuple(shard.master.shape)}."
                    )
            shard.master.copy_(loaded["param"])
            state = self.optimizer.state[master]
            # Into the existing moments, which forked processes do not inherit (host_zeros).
            for key in ("exp_avg", "exp_avg_sq"):
                # dist-ckpt hands back the target itself, detached: nothing to copy then.
                if loaded[key].data_ptr() != state[key].data_ptr():
                    state[key].copy_(loaded[key])
            state.pop("step", None)
        # A checkpoint of GPU tables has their step with the other optimizer's groups, which
        # this member does not see: take the chained optimizer's common step instead.
        self._step_pending = step is None
        if step is not None:
            self._set_step(step)

    def _set_step(self, step: int) -> None:
        for master in self.masters:
            self.optimizer.state[master]["step"] = torch.tensor(float(step), dtype=torch.float32)

    def adopt_chain_step(self, step) -> None:
        """Called by ChainedOptimizer.load_state_dict with the step of the other members."""
        if not self._step_pending:
            return
        if step is None:
            raise RuntimeError(
                "The checkpoint has no Adam step for the Engram host tables, and the other "
                "optimizers have none to take it from."
            )
        self._set_step(step)
        self._step_pending = False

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
    from ..models.engram.host_table import host_zeros
    from . import _get_param_groups  # The package imports this module.

    found = list(_host_table_modules(model_chunks))
    if not found:
        return None
    if config.optimizer != "adam" or not config.decoupled_weight_decay:
        raise ValueError(
            "Engram host tables (--engram-host-tables) are updated with AdamW: use "
            "--optimizer adam with decoupled weight decay."
        )
    if config.dsa_indexer_clip_grad is not None:
        # The chained optimizer's split norms would leave out the host gradients.
        raise ValueError("Engram host tables do not support dsa_indexer_clip_grad.")
    ep_group = found[0][1].ep_group
    ep_size = 1 if ep_group is None else ep_group.size()
    world_size = torch.distributed.get_world_size() if torch.distributed.is_initialized() else 1
    if ep_size != world_size:
        # Ranks outside the EP group (pipeline stages, data-parallel replicas) would clip with
        # another norm and update replicated rows independently.
        raise ValueError(
            f"Engram host tables require expert parallelism over every rank: the EP group has "
            f"{ep_size} of {world_size} ranks."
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
    for master in masters:
        # Allocated now, as torch would at the first step, so a host that cannot hold the
        # moments fails at startup rather than hours later on some ranks only.
        inner.state[master] = {
            "step": torch.tensor(0.0, dtype=torch.float32),
            "exp_avg": host_zeros(master.shape, torch.float32),
            "exp_avg_sq": host_zeros(master.shape, torch.float32),
        }
    # Each EP rank owns distinct rows; TP and expert-DP replicas are excluded by validation.
    return HostTableOptimizer(inner, config, shards, masters, ep_group)
