# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""dist-ckpt save and resume of Engram host tables and their optimizer state."""

import pytest
import torch

from megatron.core import parallel_state
from megatron.core.dist_checkpointing import load, save
from megatron.core.optimizer.host_table_optimizer import HostTableOptimizer
from tests.unit_tests.dist_checkpointing import TempNamedDir

from ._test_utils import mapped_in_forked_child
from .test_host_tables_training import model_parallel  # noqa: F401 (autouse fixture)
from .test_host_tables_training import _batches, _build, _gpu_table_state, _host_table_state, _train

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")

FULLY_RESHARDABLE = {
    "distrib_optim_sharding_type": "fully_reshardable",
    "chained_optim_avoid_prefix": True,
}


def _model_state(ddp):
    metadata = {"dp_cp_group": parallel_state.get_data_parallel_group(with_context_parallel=True)}
    return ddp.module.sharded_state_dict(metadata=metadata)


def _save(ddp, optimizer, directory):
    model_state = _model_state(ddp)
    save(
        {
            "model": model_state,
            "optimizer": optimizer.sharded_state_dict(model_state, metadata=FULLY_RESHARDABLE),
        },
        directory,
    )


def _initialize_state(optimizer):
    # Without TE or Apex the distributed optimizer builds a load template only from allocated
    # state. Training would have stepped already; the load below overwrites all of it.
    for child in optimizer.chained_optimizers:
        inner = getattr(child, "optimizer", None)
        if hasattr(inner, "dummy_step") and len(inner.state) == 0:
            inner.dummy_step()


def _load(ddp, optimizer, directory, with_optimizer=True):
    _initialize_state(optimizer)
    model_state = _model_state(ddp)
    template = {"model": model_state}
    if with_optimizer:
        template["optimizer"] = optimizer.sharded_state_dict(
            model_state, is_loading=True, metadata=FULLY_RESHARDABLE
        )
    loaded = load(template, directory)
    ddp.module.load_state_dict(loaded["model"])
    if with_optimizer:
        optimizer.load_state_dict(loaded["optimizer"])
    else:
        optimizer.reload_model_params()


def _host_child(optimizer):
    return next(c for c in optimizer.chained_optimizers if isinstance(c, HostTableOptimizer))


def _assert_same_host_state(left_ddp, left_optimizer, right_ddp, right_optimizer):
    for left, right in zip(_host_table_state(left_optimizer), _host_table_state(right_optimizer)):
        for key in ("master", "exp_avg", "exp_avg_sq"):
            assert torch.equal(left[key], right[key]), key
    for left, right in zip(left_ddp.module.embedding.tables, right_ddp.module.embedding.tables):
        assert torch.equal(left.host_table_shard.weight, right.host_table_shard.weight)
    left_child, right_child = _host_child(left_optimizer), _host_child(right_optimizer)
    for left, right in zip(left_child.masters, right_child.masters):
        assert int(left_child.optimizer.state[left]["step"]) == int(
            right_child.optimizer.state[right]["step"]
        )
    assert torch.equal(left_ddp.module.proj.weight, right_ddp.module.proj.weight)


def test_host_round_trip_then_step(tmp_path_dist_ckpt):
    batches = _batches(steps=3, micro_batches=2)
    ddp, optimizer = _build(True)
    _train(ddp, optimizer, batches[:2])
    with TempNamedDir(tmp_path_dist_ckpt / "host_round_trip", sync=True) as directory:
        _save(ddp, optimizer, directory)
        resumed_ddp, resumed_optimizer = _build(True)
        _load(resumed_ddp, resumed_optimizer, directory)

    _train(ddp, optimizer, batches[2:])
    _train(resumed_ddp, resumed_optimizer, batches[2:])

    _assert_same_host_state(ddp, optimizer, resumed_ddp, resumed_optimizer)
    # The moments loaded in place, into memory that forked workers do not inherit.
    child = _host_child(resumed_optimizer)
    moments = [
        child.optimizer.state[m][k] for m in child.masters for k in ("exp_avg", "exp_avg_sq")
    ]
    assert not mapped_in_forked_child(moments)


def test_gpu_checkpoint_resumes_in_host_mode(tmp_path_dist_ckpt):
    batches = _batches(steps=3, micro_batches=2)
    gpu_ddp, gpu_optimizer = _build(False)
    _train(gpu_ddp, gpu_optimizer, batches[:2])
    with TempNamedDir(tmp_path_dist_ckpt / "gpu_to_host", sync=True) as directory:
        _save(gpu_ddp, gpu_optimizer, directory)
        host_ddp, host_optimizer = _build(True)
        _load(host_ddp, host_optimizer, directory)

    _train(gpu_ddp, gpu_optimizer, batches[2:])
    _train(host_ddp, host_optimizer, batches[2:])

    for gpu_state, host_state in zip(
        _gpu_table_state(gpu_ddp, gpu_optimizer), _host_table_state(host_optimizer)
    ):
        for key in ("master", "exp_avg", "exp_avg_sq"):
            assert torch.equal(host_state[key], gpu_state[key]), key
    for gpu_table, host_table in zip(
        gpu_ddp.module.embedding.tables, host_ddp.module.embedding.tables
    ):
        assert torch.equal(host_table.host_table_shard.weight, gpu_table.weight.detach().cpu())
    child = _host_child(host_optimizer)
    assert {int(child.optimizer.state[m]["step"]) for m in child.masters} == {3}


def test_load_without_optimizer_refreshes_master(tmp_path_dist_ckpt):
    ddp, optimizer = _build(True)
    _train(ddp, optimizer, _batches(steps=2, micro_batches=1))
    with TempNamedDir(tmp_path_dist_ckpt / "host_model_only", sync=True) as directory:
        _save(ddp, optimizer, directory)
        resumed_ddp, resumed_optimizer = _build(True)
        loaded = load({"model": _model_state(resumed_ddp)}, directory)
        resumed_ddp.module.load_state_dict(loaded["model"])
    for table in resumed_ddp.module.embedding.tables:
        table.host_table_shard.master.fill_(7.0)  # as if the model load had left it stale

    resumed_optimizer.reload_model_params()

    for saved, resumed in zip(ddp.module.embedding.tables, resumed_ddp.module.embedding.tables):
        shard = resumed.host_table_shard
        assert torch.equal(shard.weight, saved.host_table_shard.weight)
        assert torch.equal(shard.master, shard.weight.float())


def test_non_fully_reshardable_format_is_rejected():
    ddp, optimizer = _build(True)
    with pytest.raises(ValueError, match="fully_reshardable"):
        _host_child(optimizer).sharded_state_dict(
            _model_state(ddp), metadata={"distrib_optim_sharding_type": "dp_reshardable"}
        )


def test_save_after_resume_with_plain_dense_optimizer(tmp_path_dist_ckpt):
    # Without the hybrid device optimizer, torch Adam keeps the loaded group step and never
    # advances it; the host member must not put a diverging step in the chained groups.
    plain = dict(optimizer_cpu_offload=False, use_precision_aware_optimizer=False)
    batches = _batches(steps=4, micro_batches=1)
    ddp, optimizer = _build(True, **plain)
    _train(ddp, optimizer, batches[:2])
    with TempNamedDir(tmp_path_dist_ckpt / "plain_resume", sync=True) as directory:
        _save(ddp, optimizer, directory)
        resumed_ddp, resumed_optimizer = _build(True, **plain)
        _train(resumed_ddp, resumed_optimizer, batches[:1])  # allocates the dense load template
        _load(resumed_ddp, resumed_optimizer, directory)
    _train(resumed_ddp, resumed_optimizer, batches[2:3])

    with TempNamedDir(tmp_path_dist_ckpt / "plain_resave", sync=True) as directory:
        _save(resumed_ddp, resumed_optimizer, directory)


def test_load_targets_hold_the_current_state():
    # A key a non-strict load skips must leave the current state, not uninitialized memory.
    ddp, optimizer = _build(True)
    child = _host_child(optimizer)
    template = child.sharded_state_dict(
        _model_state(ddp), is_loading=True, metadata=FULLY_RESHARDABLE
    )
    for name, shard in child.shards:
        targets = template["host_table_state"][name]
        assert torch.equal(targets["param"].data, shard.master)
        assert targets["param"].data.data_ptr() != shard.master.data_ptr()
        assert not targets["exp_avg"].data.any() and not targets["exp_avg_sq"].data.any()


def test_wrong_shaped_optimizer_state_is_rejected():
    ddp, optimizer = _build(True)
    child = _host_child(optimizer)
    name, shard = child.shards[0]
    state = {
        "host_table_state": {
            n: {key: torch.zeros_like(s.master) for key in ("param", "exp_avg", "exp_avg_sq")}
            for n, s in child.shards
        }
    }
    state["host_table_state"][name]["param"] = torch.zeros(1, shard.master.shape[1])
    with pytest.raises(ValueError, match="shape"):
        child.load_state_dict(state)
