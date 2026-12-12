# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Engram table row shards kept in host memory.

The table weight, its FP32 main copy, gradient and Adam moments live in pageable host memory,
outside ``named_parameters()`` and the registered buffers, so module casts, DDP and the
distributed optimizer never see them. The GPU only receives the requested rows (forward) and
sends back the per-row gradient sums (backward).
"""

from __future__ import annotations

from typing import Optional

import torch
from torch import Tensor

from megatron.core.utils import nvtx_range_pop, nvtx_range_push


class HostTableShard:
    """One EP rank's row shard of an Engram table, in host memory."""

    def __init__(
        self,
        local_rows: int,
        dim: int,
        dtype: torch.dtype,
        trainable: bool,
        pin_staging: bool = True,
    ) -> None:
        self.weight = torch.empty((local_rows, dim), dtype=dtype)
        self.master: Optional[Tensor] = None
        self.grad: Optional[Tensor] = None
        self.touched: Optional[Tensor] = None
        self.pin_staging = pin_staging and torch.cuda.is_available()
        self._staging: Optional[Tensor] = None
        self._staging_free: Optional[torch.cuda.Event] = None
        if trainable:
            self.master = torch.empty((local_rows, dim), dtype=torch.float32)
            self.grad = torch.zeros((local_rows, dim), dtype=torch.float32)
            self.touched = torch.zeros(local_rows, dtype=torch.bool)

    @property
    def trainable(self) -> bool:
        """Whether this shard has a gradient and a main copy."""
        return self.master is not None

    def freeze_(self) -> None:
        """Drop the main copy and gradient: the shard is then gather-only."""
        self.master = None
        self.grad = None
        self.touched = None

    def copy_weight_(self, src: Tensor) -> None:
        """Set the weight (and the FP32 main copy when trainable) from ``src``."""
        if tuple(src.shape) != tuple(self.weight.shape):
            # copy_ would broadcast a [1, dim] source over every row.
            raise ValueError(
                f"Engram host table shape mismatch: got {tuple(src.shape)}, expected "
                f"{tuple(self.weight.shape)}."
            )
        self.weight.copy_(src)
        if self.master is not None:
            self.master.copy_(self.weight)

    def scale_grad_(self, factor) -> None:
        """Multiply the gradient by ``factor`` (a number or a one-element tensor)."""
        if isinstance(factor, Tensor):
            factor = factor.to(device="cpu")
        rows = self.touched.nonzero().squeeze(1)
        self.grad.index_copy_(0, rows, self.grad.index_select(0, rows) * factor)

    def zero_grad_(self) -> None:
        """Zero the gradient and forget which rows were touched."""
        self.grad.index_fill_(0, self.touched.nonzero().squeeze(1), 0.0)
        self.touched.zero_()

    def _touched_grad(self) -> Tensor:
        return self.grad.index_select(0, self.touched.nonzero().squeeze(1))

    def grad_sum_of_squares(self) -> Tensor:
        """Sum of the squared gradient entries, accumulated in FP64 (a host scalar)."""
        return torch.linalg.vector_norm(self._touched_grad(), dtype=torch.float64).square()

    def count_grad_zeros(self) -> int:
        """Number of zero gradient entries (untouched rows count as zero)."""
        return self.grad.numel() - int(torch.count_nonzero(self._touched_grad()))

    def refresh_master_(self) -> None:
        """Set the FP32 main copy from the weight (after the weight was loaded alone)."""
        self.master.copy_(self.weight)

    def round_master_to_weight_(self) -> None:
        """Set the weight to the FP32 main copy rounded to the weight dtype."""
        self.weight.copy_(self.master)

    def grad_norm(self) -> Tensor:
        """FP32 L2 norm of the gradient (a host scalar)."""
        return torch.linalg.vector_norm(
            self.grad.index_select(0, self.touched.nonzero().squeeze(1))
        )

    def gather(self, local_row_ids: Tensor, device: torch.device) -> Tensor:
        """Return the requested rows of ``weight`` on ``device``."""
        ids = local_row_ids.to(device="cpu", dtype=torch.int64)
        count = ids.numel()
        if not self.pin_staging or device.type != "cuda":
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
        torch.index_select(self.weight, 0, ids, out=staging)
        rows = staging.to(device, non_blocking=True)
        self._staging_free = torch.cuda.Event()
        self._staging_free.record()
        return rows

    def accumulate_(self, rows: Tensor, row_grads: Tensor) -> None:
        """Add the gradients of unique ``rows`` (host tensors) to the FP32 gradient."""
        self.grad.index_add_(0, rows, row_grads.to(torch.float32))
        self.touched[rows] = True


class HostGather(torch.autograd.Function):
    """Owner-side lookup from a host shard; backward adds the row gradients on the host."""

    @staticmethod
    def forward(ctx, anchor: Tensor, local_row_ids: Tensor, shard: HostTableShard) -> Tensor:
        """Gather rows; ``anchor`` only makes the output part of the autograd graph."""
        del anchor
        ctx.shard = shard
        ctx.save_for_backward(local_row_ids)
        return shard.gather(local_row_ids, local_row_ids.device)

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
                ctx.shard.accumulate_(unique_rows.cpu(), row_grads.cpu())
            return None, None, None
        finally:
            nvtx_range_pop(message)
