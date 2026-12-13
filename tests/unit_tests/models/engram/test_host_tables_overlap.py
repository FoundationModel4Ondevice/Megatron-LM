# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""The deferred host-table update inside DDP and the chained optimizer."""

import time

import pytest
import torch

from megatron.core.models.engram import host_workers
from megatron.core.models.engram.host_workers import HostAccumulator, HostUpdateWorker
from megatron.core.optimizer import host_table_optimizer

from . import test_host_tables_training as training
from .test_host_tables_checkpoint import FULLY_RESHARDABLE, _model_state
from .test_host_tables_training import model_parallel  # noqa: F401 (autouse fixture)
from .test_host_tables_training import _batches, _build, _host_child, _host_table_state

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")


@pytest.fixture(autouse=True)
def deferred_width(monkeypatch):
    # Row-subset AdamW equals the dense step for whole SIMD vectors only (head_dim % 16).
    monkeypatch.setattr(training, "DIM", 16)
    monkeypatch.setattr(host_workers, "_UPDATE_CHUNK_ROWS", 8)
    yield
    host_workers._UPDATE_WORKER.shutdown()


def _use_worker(monkeypatch, threaded, timeout_s=30.0):
    worker = HostUpdateWorker(threaded=threaded)
    worker.timeout_s = timeout_s
    monkeypatch.setattr(host_workers, "_UPDATE_WORKER", worker)
    return worker


def _run(ddp, optimizer, batches, worker=None, skip=(), rerun=()):
    """Train. A manual ``worker`` runs one chunk after every backward and the rest before the
    step: chunks of step t then run between the forward and backward of step t + 1, around rows
    that step already forced."""
    between = (lambda: None) if worker is None else (lambda: worker.run(1))
    for index, micro_batches in enumerate(batches):
        for attempt in range(2 if index in rerun else 1):
            ddp.zero_grad_buffer()
            optimizer.zero_grad()
            for ids in micro_batches:
                ddp(ids).backward()
                between()
            ddp.finish_grad_sync()
        if index not in skip:
            if worker is not None:
                worker.run()
            optimizer.step()


def _drain(optimizer):
    worker = host_workers._UPDATE_WORKER
    if not worker.threaded:
        worker.run()  # the last step's update
    worker.wait("test")
    return [
        {key: value.clone() for key, value in state.items()}
        for state in _host_table_state(optimizer)
    ]


def _assert_same_tables(ddp_a, opt_a, ddp_b, opt_b):
    for a, b in zip(_drain(opt_a), _drain(opt_b)):
        for key in a:
            assert torch.equal(a[key], b[key]), key
    for table_a, table_b in zip(ddp_a.module.embedding.tables, ddp_b.module.embedding.tables):
        assert torch.equal(table_a.host_table_shard.weight, table_b.host_table_shard.weight)
    child_a, child_b = _host_child(opt_a), _host_child(opt_b)
    assert child_a._current_step() == child_b._current_step()


@pytest.mark.parametrize("clip_grad", [0.0, 1e-3])
@pytest.mark.parametrize("threaded", [True, False], ids=["thread", "manual"])
def test_deferred_update_matches_synchronous(monkeypatch, threaded, clip_grad):
    batches = _batches(5, 2)
    reference = _build(True, deferred_update=False, async_accumulate=False, clip_grad=clip_grad)
    _run(*reference, batches)

    worker = _use_worker(monkeypatch, threaded)
    deferred = _build(True, clip_grad=clip_grad)
    assert all(shard.pending is not None for _, shard in _host_child(deferred[1]).shards)
    _run(*deferred, batches, worker=None if threaded else worker)

    _assert_same_tables(*reference, *deferred)


def test_lr_change_after_accept_is_not_used(monkeypatch):
    batches = _batches(1, 2)
    reference = _build(True, deferred_update=False)
    _run(*reference, batches)
    worker = _use_worker(monkeypatch, threaded=False)
    deferred = _build(True)
    _run(*deferred, batches)  # one step: its update stays pending

    for group in _host_child(deferred[1]).optimizer.param_groups:
        group["lr"], group["weight_decay"] = 0.0, 0.0  # as a scheduler would after the step
    worker.run()

    _assert_same_tables(*reference, *deferred)


def test_zero_grad_buffer_does_not_wait_for_the_update(monkeypatch):
    # A wait on a never-run manual worker would raise after 0.5 s.
    _use_worker(monkeypatch, threaded=False, timeout_s=0.5)
    ddp, optimizer = _build(True, log_num_zeros_in_grad=True)
    batches = _batches(2, 1)
    _run(ddp, optimizer, batches[:1])
    child = _host_child(optimizer)

    ddp.zero_grad_buffer()
    optimizer.zero_grad()
    ddp(batches[1][0]).backward()
    ddp.finish_grad_sync()
    child.get_grad_norm()
    child.count_zeros()

    assert any(shard.pending.any() for _, shard in child.shards)


def _slow_worker(monkeypatch):
    original = host_table_optimizer.adamw_rows_

    def slow(*args, **kwargs):
        time.sleep(0.02)
        return original(*args, **kwargs)

    monkeypatch.setattr(host_table_optimizer, "adamw_rows_", slow)
    return _use_worker(monkeypatch, threaded=True)


@pytest.mark.parametrize(
    "what",
    ["optimizer", "model-only", "params-norm", "state-dict", "reload", "load-weights", "load"],
)
def test_reads_wait_for_the_update(monkeypatch, what):
    _slow_worker(monkeypatch)
    ddp, optimizer = _build(True)
    # Built before the step, so the optimizer case does not ride on the model state's wait.
    model_state = _model_state(ddp)
    _run(ddp, optimizer, _batches(1, 1))
    child = _host_child(optimizer)
    assert any(shard.pending.any() for _, shard in child.shards)
    tables = ddp.module.embedding.tables

    if what == "params-norm":
        from megatron.training.utils.common_utils import _host_table_norm_2

        _host_table_norm_2([ddp], trainable_only=False)
    elif what == "model-only":
        # A model-only save (--no-save-optim) reads the table weight from this state alone.
        _model_state(ddp)
    elif what == "optimizer":
        optimizer.sharded_state_dict(model_state, metadata=FULLY_RESHARDABLE)
    elif what == "state-dict":
        ddp.module.state_dict()
    elif what == "reload":
        optimizer.reload_model_params()
    elif what == "load-weights":
        tables[0].host_table_shard.copy_weight_(torch.zeros_like(tables[0].weight))
    else:
        _load_own_state(child)

    assert not any(shard.pending.any() for _, shard in child.shards)


def _load_own_state(child):
    state = {
        name: {
            "param": shard.master.clone(),
            "exp_avg": torch.zeros_like(shard.master),
            "exp_avg_sq": torch.zeros_like(shard.master),
        }
        for name, shard in child.shards
    }
    child.load_state_dict({"host_table_state": state})


def test_accept_flushes_subnormals_every_hundred_steps(monkeypatch):
    _use_worker(monkeypatch, threaded=False)
    ddp, optimizer = _build(True)
    child = _host_child(optimizer)
    flushes = []
    for step in (98, 99):
        for master in child.masters:
            child.optimizer.state[master]["step"].fill_(step)
        _run(ddp, optimizer, _batches(1, 1), worker=host_workers._UPDATE_WORKER)
        flushes.append([shard.update_state[2].flush_subnormals for _, shard in child.shards])
        host_workers._UPDATE_WORKER.run()

    assert flushes == [[False] * len(child.shards), [True] * len(child.shards)]


def test_a_rebuilt_optimizer_starts_from_a_clean_worker(monkeypatch):
    worker = _use_worker(monkeypatch, threaded=True)
    monkeypatch.setattr(worker, "_error", RuntimeError("left over from before the restart"))
    ddp, optimizer = _build(True)

    _run(ddp, optimizer, _batches(2, 1))
    worker.wait("test")


@pytest.mark.parametrize("sequence", ["skip", "rerun"])
def test_pending_update_survives_skipped_and_rerun_steps(monkeypatch, sequence):
    batches = _batches(4, 2)
    kwargs = {"skip": (1,)} if sequence == "skip" else {"rerun": (1, 2)}
    reference = _build(True, deferred_update=False)
    _run(*reference, batches, **kwargs)
    worker = _use_worker(monkeypatch, threaded=False)
    deferred = _build(True)
    _run(*deferred, batches, worker=worker, **kwargs)

    _assert_same_tables(*reference, *deferred)


@pytest.mark.parametrize("threaded", [True, False], ids=["thread", "manual"])
def test_background_accumulation_matches_synchronous(monkeypatch, threaded):
    batches = _batches(2, 16)
    reference = _build(True, deferred_update=False, async_accumulate=False, clip_grad=1e-3)
    _run(*reference, batches)

    accumulator = HostAccumulator(threaded=threaded)
    monkeypatch.setattr(host_workers, "_ACCUMULATOR", accumulator)
    ddp, optimizer = _build(True, deferred_update=False, clip_grad=1e-3)
    assert all(shard.async_accumulate for _, shard in _host_child(optimizer).shards)
    for micro_batches in batches:
        ddp.zero_grad_buffer()
        optimizer.zero_grad()
        for ids in micro_batches:
            ddp(ids).backward()
            if not threaded:
                accumulator.run()  # each shard has two slots: a third submit would wait
        ddp.finish_grad_sync()
        optimizer.step()

    _assert_same_tables(*reference, ddp, optimizer)
    accumulator.shutdown()
