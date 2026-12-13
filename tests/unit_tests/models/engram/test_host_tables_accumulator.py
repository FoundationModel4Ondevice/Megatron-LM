# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Host-table gradients added on a worker thread (CPU only: no GPU, no process group)."""

import threading
import time

import pytest
import torch

from megatron.core.models.engram import host_workers
from megatron.core.models.engram.host_table import HostTableShard
from megatron.core.models.engram.host_workers import HostAccumulator

DIM = 16
ROWS = 20


@pytest.fixture(autouse=True)
def manual_accumulator(monkeypatch):
    accumulator = HostAccumulator(threaded=False)
    monkeypatch.setattr(host_workers, "_ACCUMULATOR", accumulator)
    yield accumulator
    host_workers._ACCUMULATOR.shutdown()


def _shard(async_accumulate=True):
    return HostTableShard(
        ROWS,
        DIM,
        torch.bfloat16,
        trainable=True,
        pin_staging=False,
        async_accumulate=async_accumulate,
    )


def _items(count, seed=0):
    generator = torch.Generator().manual_seed(seed)
    return [
        (
            torch.randperm(ROWS, generator=generator)[:5],
            torch.randn(5, DIM, generator=generator).to(torch.bfloat16),
        )
        for _ in range(count)
    ]


def test_submitted_gradients_match_synchronous_accumulation(manual_accumulator):
    deferred, synchronous = _shard(), _shard(async_accumulate=False)
    for index, (rows, grads) in enumerate(_items(16)):
        manual_accumulator.submit(deferred, rows, grads)
        synchronous.accumulate_(rows, grads)
        if index % 2:
            manual_accumulator.run()

    assert torch.equal(deferred.grad, synchronous.grad)
    assert torch.equal(deferred.touched, synchronous.touched)


def test_a_third_submit_waits_for_a_free_slot(manual_accumulator):
    shard = _shard()
    items = _items(3)
    for rows, grads in items[:2]:
        manual_accumulator.submit(shard, rows, grads)

    third = threading.Thread(target=manual_accumulator.submit, args=(shard, *items[2]))
    third.start()
    third.join(timeout=0.3)
    assert third.is_alive()  # both slots of the shard are in flight

    manual_accumulator.run(1)
    third.join(timeout=5)
    assert not third.is_alive()
    manual_accumulator.run()


def test_accumulator_error_latches_and_never_blocks(manual_accumulator, monkeypatch):
    original, calls = HostTableShard.accumulate_, []

    def failing(self, rows, grads):
        calls.append(1)
        if len(calls) == 2:
            raise ValueError("bad rows")
        return original(self, rows, grads)

    monkeypatch.setattr(HostTableShard, "accumulate_", failing)
    shard = _shard()
    items = _items(7)
    for rows, grads in items[:2]:
        manual_accumulator.submit(shard, rows, grads)
    manual_accumulator.run()  # item 2 fails: latched

    started = time.perf_counter()
    for rows, grads in items[2:]:
        with pytest.raises(RuntimeError, match="accumulation failed on rank 0: bad rows"):
            manual_accumulator.submit(shard, rows, grads)
    with pytest.raises(RuntimeError, match="accumulation failed on rank 0: bad rows"):
        manual_accumulator.wait("the gradient norm")
    assert time.perf_counter() - started < 1.0


def test_reads_wait_for_the_accumulation(monkeypatch):
    original = HostTableShard.accumulate_

    def slow(self, rows, grads):
        time.sleep(0.1)
        return original(self, rows, grads)

    monkeypatch.setattr(HostTableShard, "accumulate_", slow)
    accumulator = HostAccumulator(threaded=True)
    monkeypatch.setattr(host_workers, "_ACCUMULATOR", accumulator)
    shard, reference = _shard(), _shard(async_accumulate=False)
    for rows, grads in _items(3):
        accumulator.submit(shard, rows, grads)
        original(reference, rows, grads)

    assert torch.equal(shard.grad_norm(), reference.grad_norm())


def test_rerun_drops_inflight_accumulation(monkeypatch):
    accumulator = HostAccumulator(threaded=True)
    monkeypatch.setattr(host_workers, "_ACCUMULATOR", accumulator)
    shard = _shard()
    for rows, grads in _items(4):
        accumulator.submit(shard, rows, grads)

    shard.zero_grad_()  # the rerun state machine zeroes before running the step again
    time.sleep(0.05)

    assert not shard.grad.any() and not shard.touched.any()


def test_items_are_added_in_submission_order(manual_accumulator):
    # FP32 additions of values far apart in magnitude depend on their order; both slots are full
    # when the worker runs, so a worker taking the newest item first would differ.
    deferred, synchronous = _shard(), _shard(async_accumulate=False)
    generator = torch.Generator().manual_seed(3)
    rows = torch.arange(4)
    for _ in range(6):
        scales = 10.0 ** torch.randint(-3, 4, (4, 1), generator=generator)
        grads = (torch.randn(4, DIM, generator=generator) * scales).to(torch.bfloat16)
        manual_accumulator.submit(deferred, rows, grads)
        synchronous.accumulate_(rows, grads)
        if deferred.async_accumulate and len(manual_accumulator._queue) == 2:
            manual_accumulator.run()
    manual_accumulator.run()

    assert torch.equal(deferred.grad, synchronous.grad)


def test_a_failed_submit_latches_and_frees_its_slot(manual_accumulator, monkeypatch):
    shard = _shard()
    rows, grads = _items(1)[0]
    original = torch.Tensor.copy_

    def failing(self, *args, **kwargs):
        raise RuntimeError("copy engine down")

    monkeypatch.setattr(torch.Tensor, "copy_", failing)
    with pytest.raises(RuntimeError, match="copy engine down"):
        manual_accumulator.submit(shard, rows, grads)
    monkeypatch.setattr(torch.Tensor, "copy_", original)

    started = time.perf_counter()
    with pytest.raises(RuntimeError, match="accumulation failed on rank 0: copy engine down"):
        shard.wait_for_accumulation()
    assert time.perf_counter() - started < 1.0
