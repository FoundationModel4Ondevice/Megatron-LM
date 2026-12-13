# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Engram table row shards kept in host memory.

The table weight, its FP32 main copy, gradient and Adam moments live in pageable host memory,
outside ``named_parameters()`` and the registered buffers, so module casts, DDP and the
distributed optimizer never see them. The GPU only receives the requested rows (forward) and
sends back the per-row gradient sums (backward).
"""

from __future__ import annotations

import contextlib
import logging
import math
import mmap
from typing import Optional, Sequence

import torch
from torch import Tensor

from megatron.core.models.engram import host_workers
from megatron.core.utils import nvtx_range_pop, nvtx_range_push

logger = logging.getLogger(__name__)

# The deferred update needs rows of whole SIMD vectors (16 FP32 lanes with AVX-512): only then
# does the fused AdamW on row subsets give the dense step bit for bit.
_DEFERRED_WIDTH_MULTIPLE = 16
_WARNED_WIDTH = False


def host_zeros(shape: Sequence[int], dtype: torch.dtype) -> Tensor:
    """A zeroed, committed host tensor that processes forked later do not inherit.

    DataLoader workers fork after the model is built. Every step rewrites the host tables, so
    pages a worker inherited would be copied on write and the node would hold them twice. The
    tensor owns its own anonymous mapping, marked ``MADV_DONTFORK``; a forked process must not
    touch it. The mapping is released with the tensor.
    """
    nbytes = math.prod(shape) * torch.empty((), dtype=dtype).element_size()
    if nbytes == 0 or not hasattr(mmap, "MADV_DONTFORK"):
        return torch.zeros(shape, dtype=dtype)
    # Private: a shared mapping (the default) would be accounted as shmem and get no
    # transparent huge pages.
    buffer = mmap.mmap(-1, nbytes, flags=mmap.MAP_PRIVATE | mmap.MAP_ANONYMOUS)
    buffer.madvise(mmap.MADV_DONTFORK)
    tensor = torch.frombuffer(buffer, dtype=dtype).view(shape)
    # Commits the pages now (startup fails rather than step 1 on a host that cannot hold them)
    # and places them on this rank's NUMA node.
    tensor.zero_()
    return tensor


class HostTableShard:
    """One EP rank's row shard of an Engram table, in host memory."""

    def __init__(
        self,
        local_rows: int,
        dim: int,
        dtype: torch.dtype,
        trainable: bool,
        pin_staging: bool = True,
        deferred_update: bool = False,
        wait_timeout_s: Optional[float] = None,
        async_accumulate: bool = False,
    ) -> None:
        self.weight = host_zeros((local_rows, dim), dtype)
        self.master: Optional[Tensor] = None
        self.grad: Optional[Tensor] = None
        self.touched: Optional[Tensor] = None
        self.pin_staging = pin_staging and torch.cuda.is_available()
        self._staging: Optional[Tensor] = None
        self._staging_free: Optional[torch.cuda.Event] = None
        # Rows of the touched-row passes; reused, as a fresh buffer this large costs mmap and
        # page faults on every pass.
        self._scratch: Optional[Tensor] = None
        # The touched rows and a compact copy of their gradient, found once per step and shared
        # by the NaN check, scaling, norm, clipping and zero counting. None: not known yet.
        # A multiply changes the compact copy only (dirty) until write_back_grad_().
        self._touched_rows: Optional[Tensor] = torch.empty(0, dtype=torch.int64)
        self._rows_grad: Optional[Tensor] = torch.empty(0, dim, dtype=torch.float32)
        self._rows_grad_dirty = False
        # Threads of the host-side passes; the host table optimizer sets its budget here.
        self.cpu_num_threads: Optional[int] = None
        # Deferred update (see host_workers): rows not yet updated for the accepted step, the
        # lock the worker and gathers share, and the step's (exp_avg, exp_avg_sq, AdamWStep).
        self.pending: Optional[Tensor] = None
        self.lock = host_workers.RowLock()
        self.update_state: Optional[tuple] = None
        self.wait_timeout_s = wait_timeout_s
        # The backward hands its row gradients to host_workers' accumulator instead of adding
        # them itself; reads of the gradient wait for this shard's items.
        self.async_accumulate = async_accumulate and trainable
        if trainable:
            self.master = host_zeros((local_rows, dim), torch.float32)
            self.grad = host_zeros((local_rows, dim), torch.float32)
            self.touched = host_zeros((local_rows,), torch.bool)
            if deferred_update and dim % _DEFERRED_WIDTH_MULTIPLE == 0:
                self.pending = host_zeros((local_rows,), torch.bool)
            elif deferred_update:
                global _WARNED_WIDTH
                if not _WARNED_WIDTH:
                    _WARNED_WIDTH = True
                    logger.warning(
                        "Engram host tables: head_dim %d is not a multiple of %d, so the table "
                        "update runs synchronously after each step instead of overlapping the "
                        "next one.",
                        dim,
                        _DEFERRED_WIDTH_MULTIPLE,
                    )

    @property
    def trainable(self) -> bool:
        """Whether this shard has a gradient and a main copy."""
        return self.master is not None

    def wait_for_update(self, reason: str) -> None:
        """Block until the accepted step's update of this shard is finished.

        Only a shard with an update in flight waits: tables built after an in-process restart
        do not inherit the old worker's state.
        """
        if self.pending is not None and self.update_state is not None:
            host_workers._UPDATE_WORKER.wait(reason, self.wait_timeout_s)

    def wait_for_accumulation(self, reason: str = "reading the gradient") -> None:
        if self.async_accumulate:
            host_workers._ACCUMULATOR.wait(reason, shard=self, timeout_s=self.wait_timeout_s)

    def begin_update_(self, exp_avg: Tensor, exp_avg_sq: Tensor, hp) -> None:
        """Mark every row pending for the accepted step; the gradient is now the update's.

        ``touched`` and the touched-row cache are cleared, so the zero_grad that follows the
        step leaves the gradient alone: the update zeroes each row's gradient once it used it.
        """
        self.wait_for_accumulation()
        self.update_state = (exp_avg, exp_avg_sq, hp)
        self.pending.fill_(True)
        self.touched.zero_()
        self._touched_rows = torch.empty(0, dtype=torch.int64)
        self._rows_grad = self.grad.new_empty((0, self.grad.shape[1]))
        self._rows_grad_dirty = False

    def freeze_(self) -> None:
        """Drop the main copy and gradient: the shard is then gather-only."""
        self.wait_for_update("freezing the table")
        self.wait_for_accumulation()
        self.async_accumulate = False
        self.pending = None
        self.master = None
        self.grad = None
        self.touched = None
        self._touched_rows = self._rows_grad = None

    def copy_weight_(self, src: Tensor) -> None:
        """Set the weight (and the FP32 main copy when trainable) from ``src``."""
        if tuple(src.shape) != tuple(self.weight.shape):
            # copy_ would broadcast a [1, dim] source over every row.
            raise ValueError(
                f"Engram host table shape mismatch: got {tuple(src.shape)}, expected "
                f"{tuple(self.weight.shape)}."
            )
        self.wait_for_update("setting the table weight")
        self.weight.copy_(src)
        if self.master is not None:
            self.master.copy_(self.weight)

    @contextlib.contextmanager
    def _threads(self):
        previous = torch.get_num_threads()
        if self.cpu_num_threads is not None:
            torch.set_num_threads(self.cpu_num_threads)
        try:
            yield
        finally:
            torch.set_num_threads(previous)

    def _find_touched_rows(self) -> Tensor:
        return self.touched.nonzero().squeeze(1)

    def touched_grad(self) -> tuple:
        """The touched rows and a compact copy of their gradient (cached until they change)."""
        self.wait_for_accumulation()
        if self._touched_rows is None:
            with self._threads():
                rows = self._find_touched_rows()
                count = rows.numel()
                if self._scratch is None or self._scratch.shape[0] < count:
                    capacity = min(
                        self.grad.shape[0],
                        max(count, 2 * (0 if self._scratch is None else self._scratch.shape[0])),
                    )
                    self._scratch = host_zeros((capacity, self.grad.shape[1]), torch.float32)
                rows_grad = self._scratch[:count]
                torch.index_select(self.grad, 0, rows, out=rows_grad)
            self._touched_rows, self._rows_grad = rows, rows_grad
        return self._touched_rows, self._rows_grad

    def write_back_grad_(self) -> None:
        """Copy the compact gradient into the full one if a multiply changed it."""
        self.wait_for_accumulation()
        if self._rows_grad_dirty:
            with self._threads():
                self.grad.index_copy_(0, self._touched_rows, self._rows_grad)
            self._rows_grad_dirty = False

    def scale_grad_(self, factor) -> None:
        """Multiply the gradient by ``factor`` (a number or a one-element tensor)."""
        if isinstance(factor, Tensor):
            factor = factor.to(device="cpu")
        _, rows_grad = self.touched_grad()
        with self._threads():
            rows_grad.mul_(factor)
        self._rows_grad_dirty = True

    def zero_grad_(self) -> None:
        """Zero the gradient and forget which rows were touched."""
        self.wait_for_accumulation()  # a rerun drops what is still in flight
        with self._threads():
            rows = (
                self._touched_rows if self._touched_rows is not None else self._find_touched_rows()
            )
            self.grad.index_fill_(0, rows, 0.0)
            self.touched.zero_()
        self._touched_rows = torch.empty(0, dtype=torch.int64)
        self._rows_grad = self.grad.new_empty((0, self.grad.shape[1]))
        self._rows_grad_dirty = False

    def grad_sum_of_squares(self) -> Tensor:
        """Sum of the squared gradient entries, accumulated in FP64 (a host scalar)."""
        _, rows_grad = self.touched_grad()
        with self._threads():
            return torch.linalg.vector_norm(rows_grad, dtype=torch.float64).square()

    def count_grad_zeros(self) -> int:
        """Number of zero gradient entries (untouched rows count as zero)."""
        _, rows_grad = self.touched_grad()
        with self._threads():
            return self.grad.numel() - int(torch.count_nonzero(rows_grad))

    def refresh_master_(self) -> None:
        """Set the FP32 main copy from the weight (after the weight was loaded alone)."""
        self.wait_for_update("reloading the main copy")
        with self._threads():
            self.master.copy_(self.weight)

    def round_master_to_weight_(self) -> None:
        """Set the weight to the FP32 main copy rounded to the weight dtype."""
        self.wait_for_update("rounding the main copy")
        with self._threads():
            self.weight.copy_(self.master)

    def grad_norm(self) -> Tensor:
        """FP32 L2 norm of the gradient (a host scalar)."""
        _, rows_grad = self.touched_grad()
        with self._threads():
            return torch.linalg.vector_norm(rows_grad)

    def gather(
        self, local_row_ids: Tensor, device: torch.device, host_row_ids: Optional[Tensor] = None
    ) -> Tensor:
        """Return the requested rows of ``weight`` on ``device``.

        ``host_row_ids``, the same IDs already on the host, saves this table its own
        device-to-host copy (a host stall) when the caller copied the IDs of all tables at once.
        """
        if host_row_ids is None:
            host_row_ids = local_row_ids.to(device="cpu")
        ids = host_row_ids.to(dtype=torch.int64)
        if self.pending is not None:
            with self._threads():  # on the step's critical path: use the budget
                host_workers._UPDATE_WORKER.ensure_rows(self, ids)
        count = ids.numel()
        if not self.pin_staging or device.type != "cuda":
            with self._threads():
                return self.weight.index_select(0, ids).to(device)
        if self._staging_free is not None:
            # The previous host-to-device copy may still read the staging buffer.
            self._staging_free.synchronize()
        if self._staging is None or self._staging.shape[0] < count:
            # Grow geometrically: the host allocator caches retired pinned blocks and never
            # returns them, so growing to each new request count would pile them up.
            capacity = max(count, 1, 2 * (0 if self._staging is None else self._staging.shape[0]))
            self._staging = torch.empty(
                (capacity, self.weight.shape[1]), dtype=self.weight.dtype, pin_memory=True
            )
        staging = self._staging[:count]
        with self._threads():
            torch.index_select(self.weight, 0, ids, out=staging)
        rows = staging.to(device, non_blocking=True)
        self._staging_free = torch.cuda.Event()
        self._staging_free.record()
        return rows

    def accumulate_(self, rows: Tensor, row_grads: Tensor) -> None:
        """Add the gradients of unique ``rows`` (host tensors) to the FP32 gradient."""
        if self._rows_grad_dirty:
            raise RuntimeError(
                "Engram host table: accumulating into a shard with an unwritten scaled gradient; "
                "write_back_grad_() must run first."
            )
        if self.pending is not None and self.pending.index_select(0, rows).any():
            raise RuntimeError(
                "Engram host table: accumulating into rows whose update is still pending; the "
                "forward gather updates the rows it reads first."
            )
        self._touched_rows = self._rows_grad = None
        with self._threads():
            self.grad.index_add_(0, rows, row_grads.to(torch.float32))
            self.touched[rows] = True


class HostGather(torch.autograd.Function):
    """Owner-side lookup from a host shard; backward adds the row gradients on the host."""

    @staticmethod
    def forward(
        ctx,
        anchor: Tensor,
        local_row_ids: Tensor,
        shard: HostTableShard,
        host_row_ids: Optional[Tensor] = None,
    ) -> Tensor:
        """Gather rows; ``anchor`` only makes the output part of the autograd graph."""
        del anchor
        ctx.shard = shard
        ctx.save_for_backward(local_row_ids)
        return shard.gather(local_row_ids, local_row_ids.device, host_row_ids)

    @staticmethod
    def backward(ctx, grad_output: Tensor):
        """Sum repeated rows as ``_DeterministicEmbedding`` does, then add on the host."""
        message = "engram.host-table.backward"
        nvtx_range_push(message)
        try:
            (row_ids,) = ctx.saved_tensors
            if row_ids.numel() > 0:
                order = torch.argsort(row_ids, stable=True)
                sorted_rows = row_ids.index_select(0, order)
                sorted_grads = grad_output.index_select(0, order).to(torch.float32)
                unique_rows, counts = torch.unique_consecutive(sorted_rows, return_counts=True)
                row_grads = torch.segment_reduce(sorted_grads, "sum", lengths=counts)
                # Round to the table dtype first: the GPU table's gradient has that dtype.
                row_grads = row_grads.to(ctx.shard.weight.dtype)
                if ctx.shard.async_accumulate:
                    # Returns at once: the GPU backward goes on while the host adds them.
                    host_workers._ACCUMULATOR.submit(ctx.shard, unique_rows, row_grads)
                else:
                    ctx.shard.accumulate_(unique_rows.cpu(), row_grads.cpu())
            return None, None, None, None
        finally:
            nvtx_range_pop(message)
