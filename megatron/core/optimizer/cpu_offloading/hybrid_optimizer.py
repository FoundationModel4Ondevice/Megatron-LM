# Copyright (c) 2025, NVIDIA CORPORATION and Alibaba PAI. All rights reserved.
import contextlib
import os
from collections import defaultdict
from typing import Any, Dict, Optional

import torch

from .. import rounding


def _param_generator(cpu_optimizer):
    for group in cpu_optimizer.param_groups:
        for param in group["params"]:
            yield param


def default_cpu_optimizer_num_threads() -> Optional[int]:
    """Threads for the CPU optimizer step when none are configured.

    torchrun sets OMP_NUM_THREADS=1 for every rank unless it is set, which leaves the CPU
    optimizer one core. In that case, use the cores this process may run on, divided by the
    local ranks (LOCAL_WORLD_SIZE), which share them. None leaves torch's setting as it is.
    """
    if torch.get_num_threads() > 1:
        return None
    try:
        cores = len(os.sched_getaffinity(0))
    except (AttributeError, OSError):
        cores = os.cpu_count() or 1
    local_ranks = max(1, int(os.environ.get("LOCAL_WORLD_SIZE", "1") or 1))
    threads = cores // local_ranks
    return threads if threads > 1 else None


class HybridDeviceOptimizer(torch.optim.Optimizer):
    """
    HybridDeviceOptimizer is a custom optimizer designed to facilitate
    hybrid parameter updates across GPU and CPU. This optimizer allows
    users to adjust the fraction of parameters updated on the CPU and
    GPU through the `offload_fraction` parameter.

    A parameter group may also choose its owner with a boolean `cpu_offload`
    key: `True` always offloads the CUDA parameters of the group, `False`
    never offloads them. Groups without the key follow `offload_fraction`,
    which is taken over the CUDA parameters of those groups only, so a
    selected group does not consume the budget. For example, the following
    offloads only the embedding table:

        param_groups = [
            {"params": [embedding.weight], "cpu_offload": True},
            {"params": other_params},
        ]
        optimizer = HybridDeviceOptimizer(param_groups, offload_fraction=0.0, ...)

    `gpu_optimizer_kwargs` are passed to the constructor of the GPU optimizer.
    When they ask it to keep master weights (`master_weights=True`, as
    TransformerEngine's FusedAdam does for the precision-aware optimizer), the
    parameters that stay on the GPU are handed to it as they are: their master
    weights, moments and state dtypes are those of the GPU optimizer
    (`master_weight_dtype`, `exp_avg_dtype`, `store_param_remainders`, ...),
    exactly as without CPU offload, and only the offloaded parameters get an FP32
    copy on the CPU. Without them, every parameter updated in FP32 gets an FP32
    copy, also on the GPU.

    The CPU optimizer step runs with `cpu_optimizer_num_threads` threads (by
    default, see `default_cpu_optimizer_num_threads`). The updated FP32 copies
    are rounded to the GPU parameter's dtype on the CPU, into a staging buffer,
    and copied as such: half the bytes of an FP32 copy for BF16 parameters, and
    no FP32 buffer on the GPU. The rounding is that of a cast on the GPU.
    Gradients in a lower precision than the CPU copy are moved likewise and cast
    on the CPU.

    It supports bf16 mixed-precision training. Additionally, the optimizer
    implements overlapping operations for improved performance, including
    gradient transfer from device to host (D2H) and parameter transfer
    from host to device (H2D).

    Example:
        from transformer_engine.pytorch.optimizers import FusedAdam as GPUAdam
        from torch.optim import AdamW as CPUAdam
        optimizer = HybridDeviceOptimizer(
            param_groups,
            cpu_optimizer_cls=CPUAdam,
            gpu_optimizer_cls=GPUAdam,
            offload_fraction=0.5,
            param_update_in_fp32=True,
            overlap_cpu_optimizer_d2h_h2d=True,
        )
        optimizer.step()

    Note:
        This optimizer is particularly useful in scenarios where memory
        constraints are present or when leveraging both CPU and GPU resources
        can lead to performance improvements.
    """

    def __init__(
        self,
        params,
        offload_fraction=0.5,
        cpu_optimizer_cls=None,
        gpu_optimizer_cls=None,
        param_update_in_fp32: bool = False,
        pin_cpu_grads: bool = True,
        pin_cpu_params: bool = True,
        overlap_cpu_optimizer_d2h_h2d: bool = True,
        main_params_rounding: rounding.RoundingMode = "nearest",
        main_params_rounding_seed: int = 0,
        defer_sub_optimizer_init: bool = False,
        gpu_optimizer_kwargs: Optional[Dict[str, Any]] = None,
        cpu_optimizer_num_threads: Optional[int] = None,
        **kwargs,
    ):
        super(HybridDeviceOptimizer, self).__init__(
            params,
            defaults={
                # Part of defaults so that the optimizer that DistributedOptimizer rebuilds
                # from them builds its GPU optimizer the same way.
                "gpu_optimizer_kwargs": gpu_optimizer_kwargs,
                "cpu_optimizer_num_threads": cpu_optimizer_num_threads,
                "offload_fraction": offload_fraction,
                "cpu_optimizer_cls": cpu_optimizer_cls,
                "gpu_optimizer_cls": gpu_optimizer_cls,
                "param_update_in_fp32": param_update_in_fp32,
                "pin_cpu_grads": pin_cpu_grads,
                "pin_cpu_params": pin_cpu_params,
                "overlap_cpu_optimizer_d2h_h2d": overlap_cpu_optimizer_d2h_h2d,
                "main_params_rounding": main_params_rounding,
                "main_params_rounding_seed": main_params_rounding_seed,
                **kwargs,
            },
        )

        self.offload_fraction = offload_fraction
        self.cpu_optimizer_cls = cpu_optimizer_cls
        self.gpu_optimizer_cls = gpu_optimizer_cls
        self.pin_cpu_grads = pin_cpu_grads
        self.pin_cpu_params = pin_cpu_params
        self.overlap_cpu_optimizer_d2h_h2d = overlap_cpu_optimizer_d2h_h2d
        self.param_update_in_fp32 = param_update_in_fp32
        self.main_params_rounding = main_params_rounding
        self.main_params_rounding_seed = main_params_rounding_seed
        self.sub_optimizer_kwargs = kwargs
        self.gpu_optimizer_kwargs = dict(gpu_optimizer_kwargs or {})
        if cpu_optimizer_num_threads is not None and cpu_optimizer_num_threads < 1:
            raise ValueError(
                f"cpu_optimizer_num_threads must be positive, got {cpu_optimizer_num_threads}"
            )
        self.cpu_optimizer_num_threads = (
            cpu_optimizer_num_threads
            if cpu_optimizer_num_threads is not None
            else default_cpu_optimizer_num_threads()
        )
        # The GPU optimizer keeps the master weights of the parameters it owns.
        self._gpu_keeps_master_weights = bool(self.gpu_optimizer_kwargs.get("master_weights"))
        # Parameters handed to the GPU optimizer as they are, see _init_sub_optimizers.
        self._gpu_native_params = set()

        # DistributedOptimizer reads only param_groups and defaults from the optimizer that
        # the factory builds, then builds a new one over its shards. Building the
        # sub-optimizers of that first one would copy every local model parameter to FP32
        # (on the GPU for the parameters that are not offloaded) only to throw it away, so
        # the factory defers it; it then happens on first use if the optimizer is kept.
        # Not part of defaults, so the optimizer rebuilt from defaults initializes at once.
        self._sub_optimizers_initialized = False
        if not defer_sub_optimizer_init:
            self._init_sub_optimizers()
        self._register_load_state_dict_hooks()

    def _ensure_sub_optimizers(self):
        if not self._sub_optimizers_initialized:
            self._init_sub_optimizers()

    def _set_gpu_optimizer_grads(self):
        if self.param_update_in_fp32:
            for param, inner_param in self.param_to_inner_param.items():
                if param in self.gpu_params_map_cpu_copy:
                    # Skip if the param is offloaded to CPU, it should be handled
                    # in the following part.
                    continue
                if param in self._gpu_native_params and self.gpu_optimizer_kwargs.get(
                    "use_decoupled_grad"
                ):
                    # The GPU optimizer reads param.decoupled_grad itself.
                    continue
                grad = getattr(param, "decoupled_grad", param.grad)
                inner_param.grad = grad.to(inner_param.dtype) if grad is not None else None
                if inner_param is not param:
                    inner_param.requires_grad = grad is not None

    def _set_sub_optimizer_grads(self):
        # Sync only CPU-owned grads on the D2H stream. GPU casts must remain
        # on the GPU optimizer's stream, including their allocator lifetime.
        for optimizer in self.cpu_optimizers:
            for param in _param_generator(optimizer):
                gpu_param = self.cpu_copys_map_gpu_param[param]
                grad = getattr(gpu_param, "decoupled_grad", gpu_param.grad)
                if grad is None:
                    param.grad = None
                    param.requires_grad = False
                    continue

                param.requires_grad = False
                if param not in self.cpu_copy_map_grad:
                    self.cpu_copy_map_grad[param] = torch.empty(
                        param.shape, dtype=param.dtype, pin_memory=self.pin_cpu_grads, device="cpu"
                    )

                param.grad = self.cpu_copy_map_grad[param]
                if grad.dtype != param.dtype and grad.dtype.itemsize < param.dtype.itemsize:
                    # Move the gradient in its own (lower) precision and cast it on the CPU
                    # once it has arrived (see _cast_staged_grads): fewer bytes over PCIe and
                    # no cast buffer on the GPU.
                    staging = self._d2h_grad_staging.get(param)
                    if staging is None or staging.dtype != grad.dtype:
                        staging = torch.empty(
                            param.shape,
                            dtype=grad.dtype,
                            pin_memory=self.pin_cpu_grads,
                            device="cpu",
                        )
                        self._d2h_grad_staging[param] = staging
                    staging.copy_(grad, non_blocking=True)
                    self._staged_grads.setdefault(optimizer, []).append(param)
                else:
                    self.cpu_copy_map_grad[param].data.copy_(grad, non_blocking=True)
            self._cpu_optimizer_map_data_event[optimizer] = self._d2h_stream.record_event()

    def _cast_staged_grads(self, optimizer):
        """Cast the gradients moved in a lower precision, once their D2H copy is complete."""
        for param in self._staged_grads.pop(optimizer, ()):
            self.cpu_copy_map_grad[param].copy_(self._d2h_grad_staging[param])

    def _cpu_threads(self):
        """Run the CPU optimizers with cpu_optimizer_num_threads threads, then restore."""
        threads = self.cpu_optimizer_num_threads
        if threads is None or threads == torch.get_num_threads():
            return contextlib.nullcontext()

        @contextlib.contextmanager
        def scope():
            previous = torch.get_num_threads()
            torch.set_num_threads(threads)
            try:
                yield
            finally:
                torch.set_num_threads(previous)

        return scope()

    def _copy_to_gpu_through_staging(self, gpu_param, cpu_param):
        """Round ``cpu_param`` to ``gpu_param``'s dtype on the CPU and copy that to the GPU.

        Called on the H2D stream. The staging buffer of a parameter is written again only
        after its previous copy to the GPU has completed.
        """
        staging = self._h2d_staging.get(cpu_param)
        if staging is None:
            staging = torch.empty(
                cpu_param.shape,
                dtype=gpu_param.dtype,
                pin_memory=self.pin_cpu_params,
                device="cpu",
            )
            self._h2d_staging[cpu_param] = staging
        previous_copy = self._h2d_staging_event.pop(cpu_param, None)
        if previous_copy is not None:
            previous_copy.synchronize()
        staging.copy_(cpu_param.data)
        gpu_param.data.copy_(staging, non_blocking=True)
        self._h2d_staging_event[cpu_param] = self._h2d_stream.record_event()

    def _register_param_copy_back_gpu_hook(self):
        def param_copy_back_gpu_hook_closure():
            def param_copy_back_gpu_hook(optimizer, args, kwargs):
                self._h2d_stream.wait_stream(torch.cuda.current_stream())
                with torch.cuda.stream(self._h2d_stream):
                    for param in _param_generator(optimizer):
                        gpu_param = self.cpu_copys_map_gpu_param[param]
                        if (
                            self.main_params_rounding == "nearest"
                            and gpu_param.dtype != param.dtype
                        ):
                            self._copy_to_gpu_through_staging(gpu_param, param)
                            continue
                        rounding.round(
                            gpu_param.data,
                            param.data,
                            self.main_params_rounding,
                            self.main_params_rounding_seed,
                        )
                self._h2d_stream.record_event().wait(torch.cuda.current_stream())

            return param_copy_back_gpu_hook

        def fp32_param_copy_back_gpu_hook_closure():
            def fp32_param_copy_back_gpu_hook(optimizer, args, kwargs):
                for group in self.param_groups:
                    for param in group["params"]:
                        if param in self.gpu_params_map_cpu_copy:
                            # Skip if the param is offloaded to GPU, it has been
                            # copied back in the previous hook.
                            continue

                        if param in self.param_to_fp32_param:
                            fp32_param = self.param_to_fp32_param[param]
                            rounding.round(
                                param.data,
                                fp32_param.data,
                                self.main_params_rounding,
                                self.main_params_rounding_seed,
                            )

            return fp32_param_copy_back_gpu_hook

        for optimizer in self.sub_optimizers:
            if optimizer is not self.gpu_optimizer:
                optimizer.register_step_post_hook(param_copy_back_gpu_hook_closure())
            elif self.param_update_in_fp32:
                optimizer.register_step_post_hook(fp32_param_copy_back_gpu_hook_closure())

    def step(self, closure=None, _skip_gpu_native=False):
        """
        Override the step method to perform the following operations:
            1. Sync the HDO param_groups to sub-optimizers.
            2. Sync the grads from GPU to CPU.
            3. Step the sub-optimizers.
            4. Sync the sub-optimizers state to HDO.
        """
        self._ensure_sub_optimizers()
        # Sync param_groups to sub-optimizers before each step to make sure
        # the lr, wd, etc. are up-to-date.
        self._sync_hdo_param_groups_to_sub_optimizers()

        self._set_gpu_optimizer_grads()
        self._d2h_stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(self._d2h_stream):
            self._set_sub_optimizer_grads()

        # Step the sub-optimizers.
        # dummy_step skips the GPU optimizer when it owns only native parameters, whose
        # state it has allocated instead.
        if self.gpu_optimizer and not (_skip_gpu_native and self._gpu_native_params):
            self.gpu_optimizer.step(closure)

        with self._cpu_threads():
            for cpu_optimizer in self.cpu_optimizers:
                d2h_event = self._cpu_optimizer_map_data_event.pop(cpu_optimizer, None)
                if d2h_event is not None:
                    d2h_event.synchronize()
                self._cast_staged_grads(cpu_optimizer)
                cpu_optimizer.step(closure)

        # Sync state and param_groups to HDO after each step.
        # NOTE: It is possible for the optimizer to change the properties
        #   in param_groups.
        self._sync_sub_optimizers_state_to_hdo()

    def _init_sub_optimizers(self):
        (
            self.cpu_param_groups,
            self.gpu_param_groups,
            self.gpu_params_map_cpu_copy,
            self.cpu_copys_map_gpu_param,
            self.param_to_fp32_param,
        ) = self._get_sub_optimizer_param_groups(self.offload_fraction)
        self.param_to_inner_param = {}
        self.inner_param_to_orig_param = {}
        for group in self.param_groups:
            for param in group["params"]:
                if param in self.param_to_fp32_param:
                    inner_param = self.param_to_fp32_param[param]
                elif param in self.gpu_params_map_cpu_copy:
                    inner_param = self.gpu_params_map_cpu_copy[param]
                else:
                    inner_param = param
                self.param_to_inner_param[param] = inner_param
                self.inner_param_to_orig_param[inner_param] = param
        self.fp32_param_to_orig_param = {v: k for k, v in self.param_to_fp32_param.items()}

        self.cpu_optimizers = []
        if self.overlap_cpu_optimizer_d2h_h2d:
            self.cpu_optimizers = self.build_cpu_optimizer_list(
                self.cpu_optimizer_cls, self.cpu_param_groups
            )
        elif len(self.cpu_param_groups) > 0:
            self.cpu_optimizers = [self.cpu_optimizer_cls(self.cpu_param_groups)]

        if len(self.gpu_param_groups) > 0:
            self.gpu_optimizer = self.gpu_optimizer_cls(
                self.gpu_param_groups, **self.gpu_optimizer_kwargs
            )
        else:
            self.gpu_optimizer = None
        # With master weights kept by the GPU optimizer, no GPU-owned parameter has a copy:
        # the GPU optimizer updates the parameter itself and owns its master weight.
        self._gpu_native_params = set()
        if self._gpu_keeps_master_weights:
            self._gpu_native_params = {
                param for group in self.gpu_param_groups for param in group["params"]
            }

        self.cpu_copy_map_grad: Dict[torch.Tensor, torch.Tensor] = defaultdict(torch.Tensor)
        self._d2h_stream = torch.cuda.current_stream()
        self._h2d_stream = torch.cuda.current_stream()
        if self.overlap_cpu_optimizer_d2h_h2d:
            self._d2h_stream = torch.cuda.Stream()
            self._h2d_stream = torch.cuda.Stream()
        self._cpu_optimizer_map_data_event = dict()
        # CPU buffers in the GPU-side dtype for the D2H gradient and H2D parameter copies.
        self._d2h_grad_staging: Dict[torch.Tensor, torch.Tensor] = {}
        self._staged_grads: Dict[torch.optim.Optimizer, list] = {}
        self._h2d_staging: Dict[torch.Tensor, torch.Tensor] = {}
        self._h2d_staging_event: Dict[torch.Tensor, Any] = {}

        # Set before the hooks are registered: registering them reads self.sub_optimizers,
        # which would otherwise initialize the sub-optimizers again, without end.
        self._sub_optimizers_initialized = True
        self._register_param_copy_back_gpu_hook()

    @staticmethod
    def build_cpu_optimizer_list(cpu_optimizer_cls, cpu_param_groups):
        """Build several cpu optimizers to enable overlap. Currently we naively
        assign each parameter to an individual optimizer.

        Args:
            cpu_optimizer_cls (Type[torch.optim.Optimizer]): A torch optimizer class
            cpu_param_groups (List[Dict[str, Any]]): The CPU parameter groups
        """
        cpu_optimizers = []

        if len(cpu_param_groups) == 0:
            return cpu_optimizers

        for group in cpu_param_groups:
            group_defaults = group.copy()
            params = group_defaults.pop("params")
            if isinstance(params, torch.Tensor):
                params = [params]
            for param in params:
                _cpu_param_group = group_defaults.copy()
                _cpu_param_group["params"] = [param]
                cpu_optimizers.append(cpu_optimizer_cls([_cpu_param_group]))
        return cpu_optimizers

    def _get_sub_optimizer_param_groups(self, offload_fraction: float):
        # A boolean group-level ``cpu_offload`` selects the owner of the group's parameters
        # (True: CPU, False: GPU). Only the groups without it share the fraction budget.
        params = []
        for group in self.param_groups:
            if isinstance(group.get("cpu_offload"), bool):
                continue
            params.extend(group["params"])
        params_total_numel = sum([param.numel() for param in params])
        gpu_params_total_numel = sum([param.numel() for param in params if param.is_cuda])
        cpu_params_total_numel = params_total_numel - gpu_params_total_numel
        offload_threshold = gpu_params_total_numel * offload_fraction
        offload_params_numel = 0
        cpu_param_groups = []
        gpu_param_groups = []
        gpu_params_map_cpu_copy = {}
        cpu_copys_map_gpu_param = {}
        param_to_fp32_param = {}
        for group in self.param_groups:
            gpu_group = group.copy()
            cpu_group = group.copy()
            gpu_group["params"] = []
            cpu_group["params"] = []
            group_cpu_offload = group.get("cpu_offload")
            if not isinstance(group_cpu_offload, bool):
                group_cpu_offload = None
            for param in group["params"]:
                orig_param = param
                cpu_copy = False
                if group_cpu_offload is None:
                    offload_param = offload_params_numel < offload_threshold and param.is_cuda
                else:
                    offload_param = group_cpu_offload and param.is_cuda
                if offload_param:
                    param = param.detach().clone().cpu().pin_memory()
                    if group_cpu_offload is None:
                        offload_params_numel += param.numel()
                    cpu_copy = True
                if (
                    self.param_update_in_fp32
                    and param.dtype != torch.float32
                    and (cpu_copy or not self._gpu_keeps_master_weights)
                ):
                    param = param.detach().clone().float()
                    if cpu_copy and self.pin_cpu_params and self.main_params_rounding != "nearest":
                        # With nearest rounding the copy to the GPU goes through a pinned
                        # staging buffer in the GPU dtype (_copy_to_gpu_through_staging).
                        param = param.pin_memory()
                    param_to_fp32_param[orig_param] = param

                if cpu_copy:
                    gpu_params_map_cpu_copy[orig_param] = param
                    cpu_copys_map_gpu_param[param] = orig_param

                if param.is_cuda:
                    gpu_group["params"].append(param)
                else:
                    cpu_group["params"].append(param)
            if len(gpu_group["params"]) != 0:
                gpu_param_groups.append(gpu_group)
            if len(cpu_group["params"]) != 0:
                cpu_param_groups.append(cpu_group)

        return (
            cpu_param_groups,
            gpu_param_groups,
            gpu_params_map_cpu_copy,
            cpu_copys_map_gpu_param,
            param_to_fp32_param,
        )

    def _sync_sub_optimizers_state_to_hdo(self):
        """
        Update HDO state attribute to sub-optimizers.
        """

        # optimizer.state:
        # {
        #    torch.nn.Parameter: {
        #        str: Any,
        #    },
        #    ...
        # }
        new_state = defaultdict(dict)
        for optimizer in self.sub_optimizers:
            for param in optimizer.state:
                orig_param = self.inner_param_to_orig_param[param]
                new_state[orig_param] = optimizer.state[param]
                if self.param_update_in_fp32 and param not in self._gpu_native_params:
                    # The GPU optimizer keeps its own "master_param" state for native ones.
                    new_state[orig_param]["master_param"] = param
        self.state = new_state

        # FusedAdam keeps its counter in GPU parameter groups, whereas Torch
        # AdamW keeps per-parameter counters in state. Mirror the counters into
        # every outer group, including groups owned only by the CPU, so that
        # checkpoints and ChainedOptimizer step alignment see one current value.
        param_to_group = {p: group for group in self.param_groups for p in group["params"]}
        updated_groups = set()
        if self.gpu_optimizer is not None:
            for group in self.gpu_optimizer.param_groups:
                # Torch Adam/AdamW advance per-parameter counters; their group
                # step is only the stale value copied from HDO before the update.
                # FusedAdam instead advances the group counter itself.
                step = next(
                    (
                        int(self.gpu_optimizer.state[param]["step"])
                        for param in group["params"]
                        if "step" in self.gpu_optimizer.state.get(param, {})
                    ),
                    group.get("step"),
                )
                if step is not None:
                    orig_param = self.inner_param_to_orig_param[group["params"][0]]
                    outer_group = param_to_group[orig_param]
                    outer_group["step"] = step
                    updated_groups.add(id(outer_group))
        for optimizer in self.cpu_optimizers:
            for param, state in optimizer.state.items():
                outer_group = param_to_group[self.inner_param_to_orig_param[param]]
                if "step" in state and id(outer_group) not in updated_groups:
                    outer_group["step"] = int(state["step"])
                    updated_groups.add(id(outer_group))

    def _sync_hdo_state_to_sub_optimizers(self):
        self._ensure_sub_optimizers()
        for optimizer in self.sub_optimizers:
            new_state = defaultdict(dict)
            for group in optimizer.param_groups:
                for param in group["params"]:
                    orig_param = self.inner_param_to_orig_param[param]
                    new_state[param] = self.state[orig_param]
            optimizer.state = new_state
        self._update_fp32_params_by_new_state()
        self._move_new_state_to_right_device()

    def _sync_hdo_param_groups_to_sub_optimizers(self):
        """Sync HDO new param_groups attribute (e.g. lr, wd, etc.) to sub-optimizers."""
        param_in_param_group_index = {}
        for i, group in enumerate(self.param_groups):
            for p_id, param in enumerate(group["params"]):
                inner_param = self.param_to_inner_param[param]
                param_in_param_group_index[inner_param] = (i, p_id)

        for optimizer in self.sub_optimizers:
            new_param_groups = []
            for group in optimizer.param_groups:
                new_group = group.copy()
                # After sync-up the sub-optimizer last update, we need to sync-up the
                # HDO new param_groups attributes to the sub-optimizer.
                assert len(group["params"]) > 0, "param_groups should not be empty"
                group_id, _ = param_in_param_group_index[group["params"][0]]
                update_group_attrs = self.param_groups[group_id].copy()
                del update_group_attrs["params"]
                new_group.update(update_group_attrs)

                new_param_groups.append(new_group)
            optimizer.param_groups = new_param_groups

    def _move_new_state_to_right_device(self):
        for optimizer in self.sub_optimizers:
            for param, state in optimizer.state.items():
                for k, v in state.items():
                    if not isinstance(v, torch.Tensor):
                        continue
                    orig_param = self.inner_param_to_orig_param.get(param, param)
                    # Both owners may use the same Torch optimizer class.
                    if optimizer is not self.gpu_optimizer:
                        self.state[orig_param][k] = state[k] = v.to("cpu")
                    else:
                        self.state[orig_param][k] = state[k] = v.to("cuda")

    def _update_fp32_params_by_new_state(self):
        if not self.param_update_in_fp32:
            return
        for param, v in self.state.items():
            # Refresh every owner from the restored master, including CPU copies
            # of native FP32 parameters and GPU-owned native FP32 parameters,
            # whose inner copy is the parameter itself. The result must not
            # depend on whether the model weights were loaded first.
            if param in self._gpu_native_params:
                # Its "master_param" is the GPU optimizer's own (possibly only the remainder
                # bits of the FP32 value), set through set_scaled_state.
                continue
            inner_param = self.param_to_inner_param[param]
            master_param = v.get("master_param")
            if master_param is not None and master_param is not inner_param:
                inner_param.data.copy_(master_param)

    @torch.no_grad()
    def update_fp32_param_by_new_param(self):
        """
        Refresh optimizer copies after loading new model parameters.

        Already-FP32 parameters can also have a separate CPU copy, even though
        they are absent from param_to_fp32_param. Leaving that copy stale would
        overwrite the loaded model parameter on the first optimizer step.
        """
        self._ensure_sub_optimizers()
        for param, inner_param in self.param_to_inner_param.items():
            if inner_param is not param:
                inner_param.copy_(param)

    def _register_load_state_dict_hooks(self):
        def pre_load_state_dict_hook(self, state_dict):
            """
            Pre-load state dictionary hook to prevent loss of precision in
            mixed-precision training.

            When loading a state dictionary with `torch.load_state_dict`,
            optimizer states are reset and cast from `float32` to `bfloat16`/`float16`,
            potentially losing precision. This hook replaces parameters with
            their `float32` copies to mitigate this issue.

            Args:
                state_dict (dict): The state dictionary to be loaded.

            Returns:
                dict: The modified state dictionary with `float32` parameters.
            """
            self._ensure_sub_optimizers()
            # torch replaces each group dict with the saved one, so the placement chosen for
            # this run (``cpu_offload``) would be replaced by the one the checkpoint was
            # saved with, or dropped. Placement is not optimizer state: keep the current one.
            self._cpu_offload_before_load = [
                group.get("cpu_offload") for group in self.param_groups
            ]
            # torch casts every floating state tensor to the dtype of its parameter, which
            # would mangle the state of the GPU optimizer's own parameters (FP32 master
            # weights, int16 remainders, moments in their own dtype). Keep the saved tensors
            # to restore them after the load (see _restore_gpu_native_state).
            self._gpu_native_state_before_load = {}
            if self._gpu_native_params:
                saved_state = state_dict.get("state", {})
                for group, saved_group in zip(self.param_groups, state_dict["param_groups"]):
                    for param, param_id in zip(group["params"], saved_group["params"]):
                        if param in self._gpu_native_params and param_id in saved_state:
                            self._gpu_native_state_before_load[param] = dict(
                                saved_state[param_id]
                            )
            if not self.param_update_in_fp32:
                return state_dict

            new_state = {}
            for param, v in self.state.items():
                param = self.param_to_fp32_param.get(param, param)
                new_state[param] = v
            self.state = new_state

            for group in self.param_groups:
                for i, param in enumerate(group["params"]):
                    group["params"][i] = self.param_to_fp32_param.get(param, param)

            return state_dict

        self.register_load_state_dict_pre_hook(pre_load_state_dict_hook)

        def post_load_state_dict_hook(self):
            # 1. Replace the temporarily replaced fp32 parameters back. Please
            # refer to the documentation in `pre_load_state_dict_hook`.
            if self.param_update_in_fp32:
                new_state = {}
                for param, v in self.state.items():
                    orig_param = self.fp32_param_to_orig_param.get(param, param)
                    new_state[orig_param] = v
                self.state = new_state

                for group in self.param_groups:
                    for i, param in enumerate(group["params"]):
                        group["params"][i] = self.fp32_param_to_orig_param.get(param, param)

            # Restore this run's placement (see pre_load_state_dict_hook).
            cpu_offload_before_load = getattr(self, "_cpu_offload_before_load", None)
            if cpu_offload_before_load is not None:
                for group, cpu_offload in zip(self.param_groups, cpu_offload_before_load):
                    if cpu_offload is None:
                        group.pop("cpu_offload", None)
                    else:
                        group["cpu_offload"] = cpu_offload
                self._cpu_offload_before_load = None

            # 2. After loading state_dict, the parameters may change, and we need to
            # reinitialize the sub-optimizers to regenerate the new parameters and
            # cpu copy pairs.
            self._init_sub_optimizers()
            self._sync_hdo_param_groups_to_sub_optimizers()
            self._sync_hdo_state_to_sub_optimizers()
            self._restore_gpu_native_state(getattr(self, "_gpu_native_state_before_load", {}))
            self._gpu_native_state_before_load = {}

        self.register_load_state_dict_post_hook(post_load_state_dict_hook)

    def _initialize_gpu_native_state(self, param):
        """Allocate the GPU optimizer's state of a native parameter, as its step would."""
        state = self.gpu_optimizer.state[param]
        state.clear()
        store_param_remainders = (
            bool(self.gpu_optimizer_kwargs.get("store_param_remainders"))
            and param.dtype == torch.bfloat16
        )
        try:
            self.gpu_optimizer.initialize_state(param, store_param_remainders)
        except TypeError:
            # Older TransformerEngine: initialize_state(param) only.
            self.gpu_optimizer.initialize_state(param)
        self.state[param] = self.gpu_optimizer.state[param]

    def _restore_gpu_native_state(self, saved_states):
        """Rebuild the GPU optimizer's state of native parameters after torch's load.

        torch has cast the loaded tensors to the parameter dtype, so the state is allocated
        again in the GPU optimizer's own dtypes and the saved tensors are copied in: as they
        are when the dtype and shape agree, otherwise as values through set_scaled_state. An
        int16 remainder cannot be given as a value; the master weight then starts from the
        parameter. DistributedOptimizer sets every value again through set_scaled_state.
        """
        for param in self._gpu_native_params:
            if param not in saved_states and len(self.state.get(param, {})) == 0:
                continue
            self._initialize_gpu_native_state(param)
            state = self.state[param]
            for key, saved in saved_states.get(param, {}).items():
                if not isinstance(saved, torch.Tensor):
                    state[key] = saved
                elif key in state and isinstance(state[key], torch.Tensor):
                    if state[key].dtype == saved.dtype and state[key].shape == saved.shape:
                        state[key].copy_(saved)
                    elif saved.is_floating_point():
                        self.gpu_optimizer.set_scaled_state(param, key, saved.float())

    def is_gpu_native_param(self, param) -> bool:
        """Whether ``param`` is updated by the GPU optimizer itself, which keeps its state."""
        self._ensure_sub_optimizers()
        return param in self._gpu_native_params

    def get_unscaled_state(self, param, state_name):
        """Return a state tensor of ``param`` (an outer parameter) as FP32 values.

        Same contract as TransformerEngine's FusedAdam, which the distributed optimizer
        relies on for checkpoints: the GPU optimizer's own parameters are delegated to it,
        the state of the others is held as is (FP32, the "master_param" being the copy).
        """
        self._ensure_sub_optimizers()
        if param in self._gpu_native_params:
            return self.gpu_optimizer.get_unscaled_state(param, state_name)
        return self.state[param][state_name]

    def set_scaled_state(self, param, state_name, unscaled_state):
        """Set a state tensor of ``param`` (an outer parameter) from FP32 values.

        The state of parameters that are not the GPU optimizer's own is replaced by the
        given tensor; _sync_hdo_state_to_sub_optimizers then moves it to its owner.
        """
        self._ensure_sub_optimizers()
        if param in self._gpu_native_params:
            if len(self.gpu_optimizer.state.get(param, {})) == 0:
                self._initialize_gpu_native_state(param)
            self.gpu_optimizer.set_scaled_state(param, state_name, unscaled_state)
            # One state dict for both, so _sync_hdo_state_to_sub_optimizers keeps it.
            self.state[param] = self.gpu_optimizer.state[param]
            return
        self.state[param][state_name] = unscaled_state

    def zero_grad(self, set_to_none: bool = True):
        """
        Zero or zero to none the gradients of all the parameters in the model.
        """
        super(HybridDeviceOptimizer, self).zero_grad(set_to_none)
        for group in self.param_groups:
            for param in group["params"]:
                if hasattr(param, "decoupled_grad"):
                    if set_to_none:
                        param.decoupled_grad = None
                    else:
                        param.decoupled_grad.zero_()

    def dummy_step(self):
        """
        The dummy step can be used to initialize the potential optimizer.state,
        which can solve the problem of checkpoint loading for an inplace operation
        such as loading a torch distributed checkpoint, for example.

        A legacy Torch-format resume calls it after the model weights have been
        loaded, so it must leave the parameters unchanged: the optimizer copies
        are first refreshed from the current parameters, because the step copies
        them back, and the step runs at a zero learning rate.
        """
        self.update_fp32_param_by_new_param()
        # The GPU optimizer's own parameters only need their state allocated, in the GPU
        # optimizer's dtypes; a step would also need their decoupled gradients.
        for param in self._gpu_native_params:
            if len(self.gpu_optimizer.state.get(param, {})) == 0:
                self._initialize_gpu_native_state(param)
        # Groups without an "lr" key keep the sub-optimizer default, as before.
        learning_rates = {}
        for index, group in enumerate(self.param_groups):
            if "lr" in group:
                learning_rates[index] = group["lr"]
                group["lr"] = 0.0
            for param in group["params"]:
                if param not in self._gpu_native_params:
                    param.grad = torch.randn_like(param)
        try:
            self.step(_skip_gpu_native=True)
        finally:
            for index, learning_rate in learning_rates.items():
                self.param_groups[index]["lr"] = learning_rate
            self.zero_grad()

    @property
    def sub_optimizers(self):
        """
        Return the list of sub-optimizers.
        """
        self._ensure_sub_optimizers()
        if self.gpu_optimizer is not None:
            return self.cpu_optimizers + [self.gpu_optimizer]
        return self.cpu_optimizers
