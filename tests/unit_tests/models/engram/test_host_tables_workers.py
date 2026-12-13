# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""The deferred host-table update on bare shards (CPU only: no GPU, no process group)."""

import logging
import threading
import time

import pytest
import torch

from megatron.core.models.engram import host_table, host_workers
from megatron.core.models.engram.host_table import HostTableShard
from megatron.core.models.engram.host_workers import HostUpdateWorker, UpdateJob
from megatron.core.optimizer import host_table_optimizer
from megatron.core.optimizer.host_table_optimizer import AdamWStep

DIM = 16
LR = 1e-2


@pytest.fixture(autouse=True)
def manual_worker(monkeypatch):
    worker = HostUpdateWorker(threaded=False)
    monkeypatch.setattr(host_workers, "_UPDATE_WORKER", worker)
    monkeypatch.setattr(host_workers, "_UPDATE_CHUNK_ROWS", 8)
    yield worker
    host_workers._UPDATE_WORKER.shutdown()


def _shard(rows=37, seed=0):
    shard = HostTableShard(
        rows, DIM, torch.bfloat16, trainable=True, pin_staging=False, deferred_update=True
    )
    generator = torch.Generator().manual_seed(seed)
    shard.copy_weight_(torch.randn(rows, DIM, generator=generator).to(torch.bfloat16))
    touched = torch.randperm(rows, generator=generator)[: rows // 3]
    shard.accumulate_(touched, torch.randn(touched.numel(), DIM, generator=generator))
    return shard


def _hp(step=1, flush=False):
    return AdamWStep(
        lr=LR,
        beta1=0.9,
        beta2=0.95,
        eps=1e-8,
        weight_decay=0.1,
        step=float(step),
        flush_subnormals=flush,
    )


def _accept(worker, shard, hp, exp_avg=None, exp_avg_sq=None):
    """What the host table optimizer does at accept, for one bare shard."""
    rows = shard.weight.shape[0]
    exp_avg = torch.zeros(rows, DIM) if exp_avg is None else exp_avg
    exp_avg_sq = torch.zeros(rows, DIM) if exp_avg_sq is None else exp_avg_sq
    shard.begin_update_(exp_avg, exp_avg_sq, hp)
    worker.start(UpdateJob([shard], step=int(hp.step)))
    return exp_avg, exp_avg_sq


def _dense_reference(shard):
    master = torch.nn.Parameter(shard.master.clone())
    master.grad = shard.grad.clone()
    optimizer = torch.optim.AdamW(
        [master], lr=LR, betas=(0.9, 0.95), eps=1e-8, weight_decay=0.1, fused=True
    )
    optimizer.step()
    state = optimizer.state[master]
    return master.detach(), state["exp_avg"], state["exp_avg_sq"]


def test_forced_rows_and_chunks_give_the_dense_step(manual_worker):
    shard = _shard()
    master, exp_avg_ref, exp_avg_sq_ref = _dense_reference(shard)
    exp_avg, exp_avg_sq = _accept(manual_worker, shard, _hp())

    # The next step's first gather forces its rows (repeats included) ahead of the worker.
    gathered = shard.gather(torch.tensor([3, 3, 9, 20, 36]), torch.device("cpu"))
    assert torch.equal(gathered, master[[3, 3, 9, 20, 36]].to(torch.bfloat16))
    # Their next gradient lands while the worker still has chunks to run: the worker must
    # neither update those rows again nor zero what was added.
    next_grads = torch.randn(3, DIM, generator=torch.Generator().manual_seed(5))
    shard.accumulate_(torch.tensor([3, 9]), next_grads[:2])
    manual_worker.run(chunks=1)
    shard.accumulate_(torch.tensor([20]), next_grads[2:])
    manual_worker.run()

    assert not shard.pending.any()
    assert torch.equal(shard.master, master)
    assert torch.equal(exp_avg, exp_avg_ref) and torch.equal(exp_avg_sq, exp_avg_sq_ref)
    assert torch.equal(shard.weight, master.to(torch.bfloat16))
    expected_grad = torch.zeros_like(shard.grad)
    expected_grad[[3, 9, 20]] = next_grads
    assert torch.equal(shard.grad, expected_grad)


def test_gather_during_update_returns_updated_rows(manual_worker):
    shard = _shard()
    master, _, _ = _dense_reference(shard)
    _accept(manual_worker, shard, _hp())
    manual_worker.run(chunks=2)  # rows 0-15 done by the worker, the rest pending

    ids = torch.tensor([1, 17, 30, 17])
    assert torch.equal(shard.gather(ids, torch.device("cpu")), master[ids].to(torch.bfloat16))


def test_accumulating_into_a_pending_row_raises(manual_worker):
    shard = _shard()
    _accept(manual_worker, shard, _hp())

    with pytest.raises(RuntimeError, match="pending"):
        shard.accumulate_(torch.tensor([4]), torch.ones(1, DIM))


def test_forced_rows_are_flushed_at_step_100(manual_worker):
    shard = HostTableShard(
        24, DIM, torch.bfloat16, trainable=True, pin_staging=False, deferred_update=True
    )
    exp_avg, exp_avg_sq = torch.full((24, DIM), 1e-41), torch.full((24, DIM), 1e-41)
    _accept(manual_worker, shard, _hp(step=100, flush=True), exp_avg, exp_avg_sq)

    shard.gather(torch.tensor([2, 13]), torch.device("cpu"))
    manual_worker.run()

    assert not exp_avg.any() and not exp_avg_sq.any()


def test_update_error_latches(manual_worker, monkeypatch):
    original, calls = host_table_optimizer.adamw_rows_, []

    def failing(*args, **kwargs):
        calls.append(1)
        if len(calls) == 2:
            raise ValueError("disk on fire")
        return original(*args, **kwargs)

    monkeypatch.setattr(host_table_optimizer, "adamw_rows_", failing)
    shard = _shard()
    _accept(manual_worker, shard, _hp())
    manual_worker.run()  # latches; the worker thread would not raise either

    for attempt in (
        lambda: shard.gather(torch.tensor([30]), torch.device("cpu")),
        lambda: manual_worker.wait("checkpoint save"),
        lambda: shard.wait_for_update("checkpoint save"),  # what a save calls
        lambda: manual_worker.start(UpdateJob([shard], step=2)),
        lambda: shard.gather(torch.tensor([30]), torch.device("cpu")),
    ):
        with pytest.raises(RuntimeError, match="update failed at step 1 on rank 0: disk on fire"):
            attempt()


def test_gather_has_priority_over_the_worker(monkeypatch):
    original = host_table_optimizer.adamw_rows_

    def slow(*args, **kwargs):
        time.sleep(0.05)
        return original(*args, **kwargs)

    monkeypatch.setattr(host_table_optimizer, "adamw_rows_", slow)
    worker = HostUpdateWorker(threaded=True)
    monkeypatch.setattr(host_workers, "_UPDATE_WORKER", worker)
    shard = _shard(rows=8 * 12)
    _accept(worker, shard, _hp())
    time.sleep(0.12)

    started = time.perf_counter()
    shard.gather(torch.tensor([95]), torch.device("cpu"))
    elapsed = time.perf_counter() - started

    # At most the chunk in progress, then the forced row itself: two chunks' time.
    assert elapsed < 0.14, elapsed
    assert shard.pending.any()
    worker.wait("test")
    assert not shard.pending.any()


def test_wait_times_out(manual_worker):
    shard = _shard()
    _accept(manual_worker, shard, _hp())

    with pytest.raises(RuntimeError, match=r"rank 0.*step 1.*checkpoint save.*oldest"):
        manual_worker.wait("checkpoint save", timeout_s=0.1)


def test_other_widths_update_synchronously(monkeypatch, caplog):
    monkeypatch.setattr(host_table, "_WARNED_WIDTH", False)
    with caplog.at_level(logging.WARNING):
        shards = [
            HostTableShard(9, 8, torch.bfloat16, trainable=True, deferred_update=True)
            for _ in range(2)
        ]

    assert all(shard.pending is None for shard in shards)
    assert sum("multiple of 16" in record.getMessage() for record in caplog.records) == 1


def test_row_lock_lets_a_waiting_gather_go_first():
    # The worker releases the lock after a chunk and asks for it again at once; a gather that
    # was waiting must get it first, or a long job could starve the lookups.
    lock, order, held = host_workers.RowLock(), [], threading.Event()

    def worker():
        with lock.background():
            held.set()
            time.sleep(0.05)
        with lock.background():
            order.append("worker")

    def gather():
        with lock.urgent():
            order.append("gather")

    worker_thread = threading.Thread(target=worker)
    worker_thread.start()
    held.wait()
    gather_thread = threading.Thread(target=gather)
    gather_thread.start()
    worker_thread.join()
    gather_thread.join()

    assert order == ["gather", "worker"]


def test_forced_rows_update_with_the_shard_threads(manual_worker, monkeypatch):
    # torchrun leaves the main thread one thread; a gather's forced update sits on the step's
    # critical path and must use the optimizer's budget.
    shard = _shard()
    shard.cpu_num_threads = 3
    _accept(manual_worker, shard, _hp())
    seen, original = [], host_table_optimizer.adamw_rows_

    def recording(*args, **kwargs):
        seen.append(torch.get_num_threads())
        return original(*args, **kwargs)

    monkeypatch.setattr(host_table_optimizer, "adamw_rows_", recording)
    shard.gather(torch.tensor([5, 30]), torch.device("cpu"))

    assert seen == [3]


def test_reset_clears_a_latched_error_and_restarts(monkeypatch):
    # An in-process restart rebuilds the model and optimizer in the same process: the new tables
    # must not inherit the old worker's error, job or stopped thread.
    worker = HostUpdateWorker(threaded=True)
    monkeypatch.setattr(host_workers, "_UPDATE_WORKER", worker)
    original = host_table_optimizer.adamw_rows_

    def failing(*args, **kwargs):
        raise ValueError("disk on fire")

    monkeypatch.setattr(host_table_optimizer, "adamw_rows_", failing)
    old = _shard()
    _accept(worker, old, _hp())
    with pytest.raises(RuntimeError, match="disk on fire"):
        worker.wait("test")
    monkeypatch.setattr(host_table_optimizer, "adamw_rows_", original)

    worker.reset()
    assert old.update_state is None
    shard = _shard(seed=1)
    master, _, _ = _dense_reference(shard)
    _accept(worker, shard, _hp())
    worker.wait("test")
    assert torch.equal(shard.master, master)


def test_a_dropped_update_names_itself(manual_worker):
    # reset() drops an unfinished job; a table kept from before must not be read as updated.
    shard = _shard()
    _accept(manual_worker, shard, _hp())
    manual_worker.reset()

    with pytest.raises(RuntimeError, match="dropped"):
        shard.gather(torch.tensor([3]), torch.device("cpu"))


def test_a_finished_update_releases_its_tables(manual_worker):
    # After an in-process restart the old model's host memory must go before the new one's.
    import gc
    import weakref

    shard = _shard()
    _accept(manual_worker, shard, _hp())
    manual_worker.run()
    manual_worker.wait("the test")
    alive = weakref.ref(shard)
    del shard
    gc.collect()

    assert alive() is None


def test_an_interrupt_during_a_forced_update_stays_an_interrupt(manual_worker, monkeypatch):
    shard = _shard()
    _accept(manual_worker, shard, _hp())

    def interrupted(*args, **kwargs):
        raise KeyboardInterrupt

    monkeypatch.setattr(host_workers, "_adamw_rows", interrupted)
    with pytest.raises(KeyboardInterrupt):
        shard.gather(torch.tensor([3]), torch.device("cpu"))


def test_inprocess_restart_drops_the_host_workers_state(manual_worker, monkeypatch):
    # A restart follows a fault: the job may be unfinished, holding the old tables and moments.
    import gc
    import weakref

    from megatron.training import inprocess_restart, training

    monkeypatch.setattr(training, "destroy_global_state", lambda: None)
    monkeypatch.setattr(
        inprocess_restart.rerun_state_machine, "destroy_rerun_state_machine", lambda: None
    )
    shard = _shard()
    _accept(manual_worker, shard, _hp())  # unfinished
    alive = weakref.ref(shard)

    inprocess_restart.destroy_state()
    del shard
    gc.collect()

    assert alive() is None
