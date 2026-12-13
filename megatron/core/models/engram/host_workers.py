# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Background work of the Engram host tables: the deferred AdamW update.

At accept the host table optimizer marks every row of every shard ``pending`` and hands the
step to a worker thread, which updates the rows chunk by chunk while the next step runs. A
row's ``pending`` bit says who owns it: while set, only the update (the worker, or a gather
that needs the row first, under the shard's lock) touches its weight, main copy, moments and
gradient; once cleared, only gathers read its weight and the backward adds to its gradient.
A gather updates the pending rows it needs itself, so a lookup never reads a stale row.

The worker issues no collective and touches no GPU memory. Its errors latch: the next gather,
wait or accept raises them on the main thread, and so does every later one.
"""

from __future__ import annotations

import atexit
import collections
import contextlib
import logging
import threading
import time
from typing import List, Optional

import torch

logger = logging.getLogger(__name__)

# Rows per worker chunk: about 8 MiB of each FP32 state at 128 columns. A gather waits for at
# most the chunk in progress.
_UPDATE_CHUNK_ROWS = 16384
_SLOW_WAIT_S = 1.0


def _rank() -> int:
    if torch.distributed.is_available() and torch.distributed.is_initialized():
        return torch.distributed.get_rank()
    return 0


def _adamw_rows(shard, rows, keep=None) -> None:
    # Looked up at call time: the optimizer package imports this module's package.
    from megatron.core.optimizer import host_table_optimizer

    exp_avg, exp_avg_sq, hp = shard.update_state
    host_table_optimizer.adamw_rows_(shard, exp_avg, exp_avg_sq, rows, hp, keep=keep)


class RowLock:
    """A shard's lock; a gather waiting for it goes before the worker's next chunk."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._condition = threading.Condition()
        self._urgent = 0

    @contextlib.contextmanager
    def urgent(self):
        """Hold the lock for a gather."""
        with self._condition:
            self._urgent += 1
        try:
            with self._lock:
                yield
        finally:
            with self._condition:
                self._urgent -= 1
                self._condition.notify_all()

    @contextlib.contextmanager
    def background(self):
        """Hold the lock for one worker chunk, after any waiting gather."""
        with self._condition:
            self._condition.wait_for(lambda: self._urgent == 0)
        with self._lock:
            yield


class UpdateJob:
    """One accepted step's update of some shards (each holds its ``update_state``)."""

    def __init__(self, shards: List, step: int) -> None:
        self.shards = list(shards)
        self.step = step
        self.created = time.monotonic()
        self.chunks = collections.deque(
            (shard, start, min(start + _UPDATE_CHUNK_ROWS, shard.weight.shape[0]))
            for shard in self.shards
            for start in range(0, shard.weight.shape[0], _UPDATE_CHUNK_ROWS)
        )
        self.unfinished = len(self.chunks)


class HostUpdateWorker:
    """Runs the chunks of the current ``UpdateJob``.

    ``threaded=False`` runs nothing on its own: ``run()`` does the work in the calling thread
    (tests interleave it with the training steps).
    """

    def __init__(self, threaded: bool = True) -> None:
        self.threaded = threaded
        self.timeout_s = 600.0
        self.num_threads: Optional[int] = None
        self._condition = threading.Condition()
        self._job: Optional[UpdateJob] = None
        self._error: Optional[RuntimeError] = None
        self._thread: Optional[threading.Thread] = None
        self._stop = False
        self._stats = collections.Counter()
        self._wait_seconds = collections.Counter()

    # --- main thread -------------------------------------------------------------------------

    def start(self, job: UpdateJob) -> None:
        """Hand over the update of an accepted step (the previous one must be finished)."""
        self._raise_if_failed()
        with self._condition:
            assert self._job is None or self._job.unfinished == 0, "previous update unfinished"
            self._job = job
            self._condition.notify_all()
        if self.threaded and self._thread is None:
            self._stop = False
            self._thread = threading.Thread(
                target=self._loop, name="engram-host-update", daemon=True
            )
            self._thread.start()

    def ensure_rows(self, shard, ids: torch.Tensor) -> None:
        """Update the still-pending rows among ``ids`` now (a gather needs them)."""
        self._raise_if_failed()
        with shard.lock.urgent():
            self._raise_if_failed()
            pending = shard.pending.index_select(0, ids)
            if not pending.any():
                return
            if shard.update_state is None:
                raise RuntimeError(
                    "Engram host table: rows are pending for an update that reset() dropped "
                    "(the tables outlived their optimizer); rebuild the model too."
                )
            rows = torch.unique(ids[pending])
            try:
                _adamw_rows(shard, rows)
            except BaseException as error:
                self._latch(error)
                raise self._error from error
            shard.pending.index_fill_(0, rows, False)
            self._stats["forced_rows"] += rows.numel()

    def wait(self, reason: str, timeout_s: Optional[float] = None) -> None:
        """Block until the current update is finished; raise a latched error."""
        timeout_s = self.timeout_s if timeout_s is None else timeout_s
        started = time.monotonic()
        with self._condition:
            while self._job is not None and self._job.unfinished > 0 and self._error is None:
                remaining = started + timeout_s - time.monotonic()
                if remaining <= 0:
                    job = self._job
                    raise RuntimeError(
                        f"Engram host-table update: rank {_rank()} waited {timeout_s:.1f} s at "
                        f"step {job.step} for {reason}; {job.unfinished} chunks unfinished, the "
                        f"oldest {time.monotonic() - job.created:.1f} s old."
                    )
                self._condition.wait(remaining)
        waited = time.monotonic() - started
        self._wait_seconds[reason] += waited
        if waited > _SLOW_WAIT_S:
            logger.warning(
                "Engram host-table update: rank %d waited %.1f s at step %s for %s.",
                _rank(),
                waited,
                self._job.step if self._job else None,
                reason,
            )
        self._raise_if_failed()

    def run(self, chunks: Optional[int] = None) -> None:
        """Run up to ``chunks`` chunks (all by default) in the calling thread."""
        with torch.no_grad():
            done = 0
            while chunks is None or done < chunks:
                if not self._run_one():
                    return
                done += 1

    def stats(self) -> dict:
        """Counters for logging: forced rows, chunk kinds, wait seconds by reason, queue."""
        with self._condition:
            job = self._job
            queued = 0 if job is None else job.unfinished
            age = 0.0 if job is None or queued == 0 else time.monotonic() - job.created
        return {
            **self._stats,
            "queued_chunks": queued,
            "oldest_age_s": age,
            "wait_s": dict(self._wait_seconds),
        }

    def reset(self) -> None:
        """Forget the job, a latched error and the thread (for rebuilt tables in this process).

        The thread stops after its current chunk; unfinished work is dropped.
        """
        self.shutdown()
        with self._condition:
            if self._job is not None:
                for shard in self._job.shards:
                    shard.update_state = None
            self._job = None
            self._error = None
            self._stop = False
            self._stats.clear()
            self._wait_seconds.clear()

    def shutdown(self) -> None:
        """Stop the thread after its current chunk (unfinished work is dropped)."""
        with self._condition:
            self._stop = True
            self._condition.notify_all()
        if self._thread is not None:
            self._thread.join(timeout=60)
            self._thread = None

    # --- worker ------------------------------------------------------------------------------

    def _loop(self) -> None:
        if self.num_threads is not None:
            torch.set_num_threads(self.num_threads)
        with torch.no_grad():
            while True:
                with self._condition:
                    self._condition.wait_for(
                        lambda: self._stop or (self._job is not None and self._job.chunks)
                    )
                    if self._stop:
                        return
                self._run_one()

    def _run_one(self) -> bool:
        with self._condition:
            job = self._job
            if job is None or not job.chunks:
                return False
            shard, start, end = job.chunks.popleft()
        try:
            if self._error is None:
                with shard.lock.background():
                    self._update_chunk(shard, start, end)
        except BaseException as error:  # latched; keep consuming so no waiter blocks forever
            self._latch(error)
        finally:
            with self._condition:
                job.unfinished -= 1
                if job.unfinished == 0:
                    if self._error is None:
                        for done in job.shards:
                            done.update_state = None  # no row is pending: release the moments
                    # After an error the shards keep it: their waits still raise the error.
                    self._condition.notify_all()
        return True

    def _update_chunk(self, shard, start: int, end: int) -> None:
        pending = shard.pending[start:end]
        if not pending.any():
            self._stats["skipped_chunks"] += 1
            return
        if pending.all():
            _adamw_rows(shard, slice(start, end))
            self._stats["whole_chunks"] += 1
        else:  # some rows were updated early for a gather
            _adamw_rows(shard, slice(start, end), keep=(~pending).nonzero().squeeze(1) + start)
            self._stats["mixed_chunks"] += 1
        pending.fill_(False)

    def _latch(self, error: BaseException) -> None:
        with self._condition:
            if self._error is None:
                step = self._job.step if self._job is not None else None
                self._error = RuntimeError(
                    f"Engram host-table update failed at step {step} on rank {_rank()}: {error}"
                )
                self._error.__cause__ = error
            self._condition.notify_all()

    def _raise_if_failed(self) -> None:
        if self._error is not None:
            raise self._error


_UPDATE_WORKER = HostUpdateWorker()


@atexit.register
def _shutdown_at_exit() -> None:
    _UPDATE_WORKER.shutdown()
