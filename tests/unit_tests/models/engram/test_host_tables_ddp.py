# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""DDP scales, checks and zeroes the gradients of Engram host tables with its own buffers."""

import pytest
import torch

from megatron.core import parallel_state
from megatron.core.distributed import DistributedDataParallel, DistributedDataParallelConfig
from megatron.core.models.engram.distributed_embedding import EPShardedMultiTableEmbedding
from megatron.core.transformer import TransformerConfig
from tests.unit_tests.test_utilities import Utils

from ._test_utils import make_module_config

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")

# At least three rows per EP rank at 8 ranks.
TABLE_SIZES = (41, 97)
# Requests per table: every row once, then random rows, so every EP rank owns requested rows.
REQUESTS = 128
DIM = 8


class _Toy(torch.nn.Module):
    def __init__(self):
        super().__init__()
        config = make_module_config(dtype=torch.bfloat16, deterministic_mode=True)
        self.embedding = EPShardedMultiTableEmbedding(
            config=config,
            table_sizes=TABLE_SIZES,
            embedding_dim=DIM,
            init_method=config.init_method,
            host_tables=True,
            ep_group=parallel_state.get_expert_model_parallel_group(),
        )
        # Every data-parallel rank owns part of it at 8 ranks.
        self.proj = torch.nn.Linear(DIM, 128, bias=False, dtype=torch.bfloat16)

    def forward(self, ids):
        return self.proj(self.embedding(ids)).float().sum()


@pytest.fixture
def ddp(request):
    Utils.initialize_model_parallel(expert_model_parallel_size=Utils.world_size)
    torch.manual_seed(0)
    ddp_config = DistributedDataParallelConfig(
        **{"grad_reduce_in_fp32": True, **getattr(request, "param", {})}
    )
    model = DistributedDataParallel(
        TransformerConfig(num_attention_heads=1, num_layers=1), ddp_config, _Toy().cuda()
    )
    yield model
    Utils.destroy_model_parallel()


def _ids(seed):
    generator = torch.Generator().manual_seed(seed)
    columns = []
    for size in TABLE_SIZES:
        ids = torch.cat(
            [torch.arange(size), torch.randint(0, size, (REQUESTS - size,), generator=generator)]
        )
        columns.append(ids[torch.randperm(REQUESTS, generator=generator)].view(8, 16))
    return torch.stack(columns, dim=-1).cuda()


def _shards(model):
    return [table.host_table_shard for table in model.module.embedding.tables]


def test_ddp_collects_host_shards(ddp):
    assert [id(shard) for shard in ddp.host_table_shards] == [id(s) for s in _shards(ddp)]
    buffered = {
        param.data_ptr()
        for buffer in ddp.buffers + ddp.expert_parallel_buffers
        for param in buffer.params
    }
    assert ddp.module.proj.weight.data_ptr() in buffered
    assert all(shard.weight.device.type == "cpu" for shard in ddp.host_table_shards)


def test_finish_grad_sync_applies_expert_factor(ddp):
    if Utils.world_size > 1:
        # Host rows take the expert buckets' factor: the mean over the data-parallel ranks.
        assert ddp.expert_gradient_scaling_factor == pytest.approx(1.0 / Utils.world_size)
    else:
        ddp.expert_gradient_scaling_factor = 0.25
    factor = ddp.expert_gradient_scaling_factor
    ddp(_ids(0)).backward()
    for shard in ddp.host_table_shards:
        shard.wait_for_accumulation()  # read directly, not through a waiting accessor
    unscaled = [shard.grad.clone() for shard in ddp.host_table_shards]
    assert all(grad.any() for grad in unscaled)

    ddp.finish_grad_sync()

    for shard, grad in zip(ddp.host_table_shards, unscaled):
        shard.write_back_grad_()
        assert torch.equal(shard.grad, grad * factor)


def test_scale_gradients_scales_host_grads(ddp):
    ddp(_ids(0)).backward()
    for shard in ddp.host_table_shards:
        shard.wait_for_accumulation()  # read directly, not through a waiting accessor
    unscaled = [shard.grad.clone() for shard in ddp.host_table_shards]

    ddp.scale_gradients(torch.tensor(0.5, device="cuda"))

    for shard, grad in zip(ddp.host_table_shards, unscaled):
        shard.write_back_grad_()
        assert torch.equal(shard.grad, grad * 0.5)


def _added_grads(ddp):
    for shard in ddp.host_table_shards:
        shard.wait_for_accumulation()  # read directly, not through a waiting accessor
    return [shard.grad.clone() for shard in ddp.host_table_shards]


def test_zero_grad_buffer_discards_previous_attempt(ddp):
    ddp(_ids(0)).backward()
    once = _added_grads(ddp)
    assert all(grad.any() for grad in once)
    ddp(_ids(1)).backward()
    ddp.zero_grad_buffer()
    for shard in ddp.host_table_shards:
        assert not shard.grad.any() and not shard.touched.any()

    ddp(_ids(0)).backward()

    for again, grad in zip(_added_grads(ddp), once):
        assert torch.equal(again, grad)


@pytest.mark.parametrize("ddp", [{"check_for_nan_in_grad": True}], indirect=True)
def test_nan_check_covers_host_grads(ddp):
    ddp(_ids(0)).backward()
    _added_grads(ddp)
    # On every rank, so every rank raises.
    shard = ddp.host_table_shards[1]
    shard.grad[0, 0] = float("nan")
    shard.touched[0] = True

    with pytest.raises(RuntimeError, match="NaN"):
        ddp.finish_grad_sync()


def test_bf16_gradient_accumulation_is_rejected():
    Utils.initialize_model_parallel(expert_model_parallel_size=Utils.world_size)
    try:
        with pytest.raises(ValueError, match="grad_reduce_in_fp32"):
            DistributedDataParallel(
                TransformerConfig(num_attention_heads=1, num_layers=1),
                DistributedDataParallelConfig(grad_reduce_in_fp32=False),
                _Toy().cuda(),
            )
    finally:
        Utils.destroy_model_parallel()


class _Sized:
    """A process group that reports another size; everything else is the real group's."""

    def __init__(self, group, size):
        self._group, self._size = group, size

    def size(self):
        return self._size

    def __getattr__(self, name):
        return getattr(self._group, name)


@pytest.mark.parametrize(
    "group, message",
    [
        ("expt_dp_group", "expert data-parallel"),
        ("tp_group", "tensor-parallel"),
        ("dp_cp_group", "context-parallel"),
    ],
)
def test_unsupported_topology_is_rejected_in_core(monkeypatch, group, message):
    # Core callers can build host tables without the training-side validation.
    from megatron.core.process_groups_config import ProcessGroupCollection

    setup = ProcessGroupCollection.setup_process_groups_for_ddp

    def resized(*args, **kwargs):
        groups = setup(*args, **kwargs)
        # Context parallelism is read as dp_cp size / dp size: double the dp_cp group for 2.
        size = 2 * Utils.world_size if group == "dp_cp_group" else 2
        groups[group] = _Sized(groups[group], size)
        return groups

    monkeypatch.setattr(ProcessGroupCollection, "setup_process_groups_for_ddp", resized)
    Utils.initialize_model_parallel(expert_model_parallel_size=Utils.world_size)
    try:
        with pytest.raises(ValueError, match=message):
            DistributedDataParallel(
                TransformerConfig(num_attention_heads=1, num_layers=1),
                DistributedDataParallelConfig(grad_reduce_in_fp32=True),
                _Toy().cuda(),
            )
    finally:
        Utils.destroy_model_parallel()
