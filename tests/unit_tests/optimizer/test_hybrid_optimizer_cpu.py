# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""CPU-only tests of HybridDeviceOptimizer and of loading its checkpoints."""

import contextlib
from types import SimpleNamespace
from unittest import mock

import pytest
import torch

from megatron.core.optimizer.cpu_offloading import hybrid_optimizer
from megatron.core.optimizer.cpu_offloading.hybrid_optimizer import (
    HybridDeviceOptimizer,
    default_cpu_optimizer_num_threads,
)
from megatron.core.optimizer.optimizer import (
    find_saved_param_group,
    get_param_group_identifier_tuple,
)


class _FakeStream:
    def wait_stream(self, *_):
        pass

    def record_event(self, *_):
        return self

    def wait(self, *_):
        pass

    def synchronize(self):
        pass


@contextlib.contextmanager
def _cuda_streams_stubbed():
    with mock.patch.object(torch.cuda, "current_stream", lambda *a, **k: _FakeStream()), \
        mock.patch.object(torch.cuda, "Stream", _FakeStream), \
        mock.patch.object(torch.cuda, "stream", lambda *_: contextlib.nullcontext()):
        yield


@pytest.mark.parametrize("defer_sub_optimizer_init", [False, True])
def test_construction_does_not_recurse(defer_sub_optimizer_init):
    """Registering the copy-back hooks reads param_groups, which must not build the
    sub-optimizers again (it recursed until RecursionError)."""
    with _cuda_streams_stubbed():
        selected = torch.nn.Parameter(torch.zeros(2))
        other = torch.nn.Parameter(torch.zeros(3))
        optimizer = HybridDeviceOptimizer(
            [{"params": [selected], "cpu_offload": True}, {"params": [other]}],
            offload_fraction=0.0,
            cpu_optimizer_cls=torch.optim.AdamW,
            gpu_optimizer_cls=torch.optim.AdamW,
            lr=0.01,
            defer_sub_optimizer_init=defer_sub_optimizer_init,
        )
        optimizer.state_dict()
        assert len(optimizer.sub_optimizers) == 2


def test_cpu_optimizer_num_threads_must_be_positive():
    with pytest.raises(ValueError):
        HybridDeviceOptimizer(
            [torch.nn.Parameter(torch.zeros(2))],
            cpu_optimizer_cls=torch.optim.AdamW,
            gpu_optimizer_cls=torch.optim.AdamW,
            cpu_optimizer_num_threads=0,
            defer_sub_optimizer_init=True,
        )


@pytest.mark.parametrize(
    "torch_threads, cores, local_world_size, expected",
    [
        pytest.param(1, 32, "8", 4, id="torchrun-default-one-thread"),
        pytest.param(1, 32, None, 32, id="single-process"),
        pytest.param(1, 8, "8", None, id="one-core-per-rank"),
        pytest.param(6, 32, "8", None, id="threads-set-by-user"),
    ],
)
def test_default_cpu_optimizer_num_threads(
    monkeypatch, torch_threads, cores, local_world_size, expected
):
    monkeypatch.setattr(hybrid_optimizer.torch, "get_num_threads", lambda: torch_threads)
    monkeypatch.setattr(hybrid_optimizer.os, "sched_getaffinity", lambda _: set(range(cores)))
    if local_world_size is None:
        monkeypatch.delenv("LOCAL_WORLD_SIZE", raising=False)
    else:
        monkeypatch.setenv("LOCAL_WORLD_SIZE", local_world_size)
    assert default_cpu_optimizer_num_threads() == expected


def test_cpu_threads_scope_restores_torch_threads():
    previous = torch.get_num_threads()
    target = 1 if previous > 1 else 2
    holder = SimpleNamespace(cpu_optimizer_num_threads=target)
    try:
        with HybridDeviceOptimizer._cpu_threads(holder):
            assert torch.get_num_threads() == target
            raise RuntimeError("step failed")
    except RuntimeError:
        pass
    assert torch.get_num_threads() == previous


def _identifier(**group):
    return get_param_group_identifier_tuple({"params": [], **group})


def test_find_saved_param_group_ignores_cpu_offload_change():
    saved_offloaded = {"step": 7, "tag": "offloaded"}
    saved = {_identifier(max_lr=0.1, cpu_offload=True): saved_offloaded}
    # The selection changed between save and load: the same group, now on the GPU.
    assert find_saved_param_group(_identifier(max_lr=0.1, cpu_offload=False), saved) is (
        saved_offloaded
    )
    assert find_saved_param_group(_identifier(max_lr=0.1), saved) is saved_offloaded
    # Any other difference still finds nothing.
    assert find_saved_param_group(_identifier(max_lr=0.2, cpu_offload=False), saved) is None


def test_find_saved_param_group_prefers_exact_match():
    on_cpu = {"tag": "cpu"}
    on_gpu = {"tag": "gpu"}
    saved = {
        _identifier(max_lr=0.1, cpu_offload=True): on_cpu,
        _identifier(max_lr=0.1, cpu_offload=False): on_gpu,
    }
    assert find_saved_param_group(_identifier(max_lr=0.1, cpu_offload=False), saved) is on_gpu
    assert find_saved_param_group(_identifier(max_lr=0.1, cpu_offload=True), saved) is on_cpu
