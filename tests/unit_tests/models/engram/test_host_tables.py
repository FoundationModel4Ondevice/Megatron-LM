# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Engram tables kept in host memory behind the EP lookup (single rank)."""

import pytest
import torch

from megatron.core.models.engram.distributed_embedding import EPShardedMultiTableEmbedding
from megatron.core.models.engram.host_table import HostTableShard

from ._test_utils import make_module_config, mapped_in_forked_child

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")

TABLE_SIZES = (11, 13)
DIM = 8


def _build(host_tables, dtype=torch.bfloat16):
    torch.manual_seed(1234)
    config = make_module_config(dtype=dtype, deterministic_mode=True)
    embedding = EPShardedMultiTableEmbedding(
        config=config,
        table_sizes=TABLE_SIZES,
        embedding_dim=DIM,
        init_method=config.init_method,
        host_tables=host_tables,
    )
    return embedding.cuda()


def _random_ids(generator, shape, high=None):
    return torch.stack(
        [torch.randint(0, high or size, shape, generator=generator) for size in TABLE_SIZES], dim=-1
    ).cuda()


def test_gather_matches_gpu_lookup():
    gpu, host = _build(False), _build(True)
    ids = _random_ids(torch.Generator().manual_seed(0), (4, 16))

    expected, output = gpu(ids), host(ids)

    assert output.device == expected.device and output.dtype == expected.dtype
    assert torch.equal(output, expected)
    assert output.requires_grad


def test_duplicate_rows_accumulate_like_main_grad():
    gpu, host = _build(False), _build(True)
    main_grads = [torch.zeros(table.weight.shape, device="cuda") for table in gpu.tables]
    requested = [torch.zeros(size, dtype=torch.bool) for size in TABLE_SIZES]
    generator = torch.Generator().manual_seed(0)
    for _ in range(3):
        # Rows below 4 only, so rows repeat within and across micro-batches.
        ids = _random_ids(generator, (2, 6), high=4)
        upstream = torch.randn(2, 6, len(TABLE_SIZES), DIM, generator=generator)
        upstream = upstream.to(torch.bfloat16).cuda()
        for table in gpu.tables:
            table.weight.grad = None
        gpu(ids).backward(upstream)
        for main_grad, table in zip(main_grads, gpu.tables):
            main_grad += table.weight.grad.float()
        host(ids).backward(upstream)
        for table_id, mask in enumerate(requested):
            mask[ids[..., table_id].reshape(-1).cpu()] = True

    for main_grad, mask, table in zip(main_grads, requested, host.tables):
        shard = table.host_table_shard
        assert torch.equal(shard.grad, main_grad.cpu())
        assert torch.equal(shard.touched, mask)


def test_empty_request_gather_and_backward():
    host = _build(True)
    ids = torch.zeros((0, len(TABLE_SIZES)), dtype=torch.int64, device="cuda")

    output = host(ids)
    assert output.shape == (0, len(TABLE_SIZES), DIM)
    output.sum().backward()

    for table in host.tables:
        assert not table.host_table_shard.grad.any()
        assert not table.host_table_shard.touched.any()


def test_module_casts_do_not_touch_host_tensors():
    config = make_module_config(dtype=torch.bfloat16)
    embedding = EPShardedMultiTableEmbedding(
        config=config,
        table_sizes=TABLE_SIZES,
        embedding_dim=DIM,
        init_method=config.init_method,
        host_tables=True,
    )
    embedding.cuda()
    embedding.to(torch.float32)

    for table in embedding.tables:
        shard = table.host_table_shard
        assert shard.weight.device.type == "cpu" and shard.weight.dtype == torch.bfloat16
        assert shard.master.device.type == "cpu" and shard.master.dtype == torch.float32
    assert not any(name.startswith("tables.") for name, _ in embedding.named_parameters())
    ids = _random_ids(torch.Generator().manual_seed(0), (2, 3))
    assert embedding(ids).device.type == "cuda"


def test_frozen_host_table_gathers_only():
    host = _build(True)
    for table in host.tables:
        table.freeze_()

    for table in host.tables:
        assert table.host_table_shard.master is None
        assert table.host_table_shard.grad is None
    output = host(_random_ids(torch.Generator().manual_seed(0), (2, 3)))
    assert not output.requires_grad


def test_copy_weight_rejects_a_wrong_shape():
    shard = HostTableShard(5, DIM, torch.bfloat16, trainable=True)
    with pytest.raises(ValueError, match="shape"):
        shard.copy_weight_(torch.zeros(1, DIM))


def test_staging_grows_geometrically():
    # Pinned blocks are cached and never returned: growing to each new count piles them up.
    shard = HostTableShard(64, DIM, torch.bfloat16, trainable=False)
    device = torch.device("cuda")
    shard.gather(torch.arange(10), device)
    assert shard._staging.shape[0] == 10
    shard.gather(torch.arange(11), device)
    assert shard._staging.shape[0] == 20
    pointer = shard._staging.data_ptr()
    shard.gather(torch.arange(15), device)
    assert shard._staging.data_ptr() == pointer


def test_forked_children_do_not_inherit_host_tables():
    # DataLoader workers fork after the model is built; every step rewrites the host tables,
    # so inherited pages would be copied on write and the node would hold them twice.
    shard = HostTableShard(64, DIM, torch.bfloat16, trainable=True, pin_staging=False)
    tensors = (shard.weight, shard.master, shard.grad, shard.touched)
    assert not mapped_in_forked_child(tensors)


def test_host_tables_are_private_memory():
    # A shared mapping would be accounted as shmem and get no transparent huge pages.
    shard = HostTableShard(64, DIM, torch.bfloat16, trainable=True, pin_staging=False)
    for tensor in (shard.weight, shard.master, shard.grad, shard.touched):
        address = tensor.data_ptr()
        with open("/proc/self/maps") as maps:
            for line in maps:
                start, end = (int(value, 16) for value in line.split()[0].split("-"))
                if start <= address < end:
                    assert line.split()[1].endswith("p"), line
                    break
            else:
                pytest.fail(f"no mapping holds {address:#x}")


def test_shard_operations_use_the_configured_cpu_threads(monkeypatch):
    # torchrun leaves each rank one thread; the row passes run with the optimizer's budget.
    shard = HostTableShard(16, DIM, torch.float32, trainable=True, pin_staging=False)
    shard.cpu_num_threads = 3
    seen = []
    for name in ("index_add_", "index_copy_", "index_fill_"):
        original = getattr(torch.Tensor, name)

        def recording(self, *args, _original=original, **kwargs):
            seen.append(torch.get_num_threads())
            return _original(self, *args, **kwargs)

        monkeypatch.setattr(torch.Tensor, name, recording)
    before = torch.get_num_threads()

    shard.accumulate_(torch.tensor([1, 2]), torch.ones(2, DIM))
    shard.scale_grad_(0.5)
    shard.write_back_grad_()
    shard.zero_grad_()

    assert len(seen) == 3 and set(seen) == {3} and torch.get_num_threads() == before


def test_accumulate_after_unwritten_scaling_raises():
    # Scaling works on a compact copy of the touched rows; adding to the full gradient before
    # that copy is written back would lose the addition.
    shard = HostTableShard(16, DIM, torch.float32, trainable=True, pin_staging=False)
    shard.accumulate_(torch.tensor([1, 2]), torch.ones(2, DIM))
    shard.scale_grad_(0.5)

    with pytest.raises(RuntimeError, match="unwritten scaled gradient"):
        shard.accumulate_(torch.tensor([3]), torch.ones(1, DIM))


def _device_to_host_copies(fn):
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CUDA]) as profile:
        fn()
        torch.cuda.synchronize()
    copies = [e for e in profile.key_averages() if "memcpy" in e.key.lower()]
    if not copies:  # the gather's host-to-device copy is always there when tracing works
        pytest.skip("the profiler recorded no CUDA copies (no CUPTI)")
    return sum(e.count for e in copies if "dtoh" in e.key.lower())


def test_one_device_to_host_copy_of_the_ids_per_lookup():
    # Each table's own copy would stall the host once per table on the step's critical path.
    host = _build(True)
    ids = _random_ids(torch.Generator().manual_seed(0), (4, 16))
    host(ids)  # warm-up: staging buffers, kernels

    assert _device_to_host_copies(lambda: host(ids)) == 1
