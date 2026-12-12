# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Training with Engram host tables matches the GPU tables with CPU-offloaded optimizer state."""

import pytest
import torch

from megatron.core import parallel_state
from megatron.core.distributed import DistributedDataParallel, DistributedDataParallelConfig
from megatron.core.models.engram.distributed_embedding import EPShardedMultiTableEmbedding
from megatron.core.optimizer import (
    OptimizerConfig,
    get_engram_config_overrides,
    get_megatron_optimizer,
)
from megatron.core.optimizer.host_table_optimizer import HostTableOptimizer
from megatron.core.optimizer_param_scheduler import OptimizerParamScheduler
from megatron.core.transformer import TransformerConfig
from megatron.core.transformer.module import MegatronModule
from tests.unit_tests.test_utilities import Utils

from ._test_utils import make_module_config

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")

# At least three rows per EP rank at 8 ranks.
TABLE_SIZES = (41, 53)
DIM = 8
LR = 1e-2


class _Toy(MegatronModule):
    def __init__(self, host_tables):
        config = make_module_config(dtype=torch.bfloat16, deterministic_mode=True)
        super().__init__(config=config)
        torch.manual_seed(1234)
        self.embedding = EPShardedMultiTableEmbedding(
            config=config,
            table_sizes=TABLE_SIZES,
            embedding_dim=DIM,
            init_method=config.init_method,
            host_tables=host_tables,
            ep_group=parallel_state.get_expert_model_parallel_group(),
        )
        self.proj = torch.nn.Linear(DIM, 1, bias=False, dtype=torch.bfloat16)

    def forward(self, ids):
        return self.proj(self.embedding(ids)).float().sum()


@pytest.fixture(autouse=True)
def model_parallel():
    Utils.initialize_model_parallel(expert_model_parallel_size=Utils.world_size)
    yield
    Utils.destroy_model_parallel()


def _optimizer_config(**overrides):
    values = dict(
        optimizer="adam",
        lr=LR,
        min_lr=LR / 10,
        weight_decay=0.1,
        bf16=True,
        use_distributed_optimizer=True,
        optimizer_cpu_offload=True,
        use_precision_aware_optimizer=True,
        optimizer_offload_fraction=0.0,
        clip_grad=0.0,
    )
    values.update(overrides)
    return OptimizerConfig(**values)


def _build(host_tables, **config_overrides):
    torch.manual_seed(0)
    model = _Toy(host_tables).cuda()
    ddp = DistributedDataParallel(
        TransformerConfig(num_attention_heads=1, num_layers=1),
        # FP32 gradient accumulation, the training default for BF16 (without --grad-reduce-in-bf16).
        DistributedDataParallelConfig(use_distributed_optimizer=True, grad_reduce_in_fp32=True),
        model,
    )
    config = _optimizer_config(**config_overrides)
    overrides = get_engram_config_overrides(config, offload_optimizer_state=not host_tables)
    return ddp, get_megatron_optimizer(config, [ddp], config_overrides=overrides)


def _batches(steps, micro_batches):
    generator = torch.Generator().manual_seed(7)
    return [
        [
            torch.stack(
                [torch.randint(0, size, (4, 5), generator=generator) for size in TABLE_SIZES],
                dim=-1,
            ).cuda()
            for _ in range(micro_batches)
        ]
        for _ in range(steps)
    ]


def _train(ddp, optimizer, batches):
    results = []
    for micro_batches in batches:
        ddp.zero_grad_buffer()
        optimizer.zero_grad()
        for ids in micro_batches:
            ddp(ids).backward()
        ddp.finish_grad_sync()
        results.append(optimizer.step())
    return results


def _gpu_table_state(ddp, optimizer):
    """FP32 main copy and moments of each GPU table, from the CPU-offloaded optimizer."""
    states = {}
    for child in optimizer.chained_optimizers:
        inner = getattr(child, "optimizer", None)
        for param, state in getattr(inner, "state", {}).items():
            if "master_param" in state:
                states[param.numel()] = state
    result = []
    for size in TABLE_SIZES:
        state = states[size * DIM]
        result.append(
            {
                "master": state["master_param"].reshape(size, DIM),
                "exp_avg": state["exp_avg"].reshape(size, DIM).cpu(),
                "exp_avg_sq": state["exp_avg_sq"].reshape(size, DIM).cpu(),
            }
        )
    return result


def _host_table_state(optimizer):
    child = next(c for c in optimizer.chained_optimizers if isinstance(c, HostTableOptimizer))
    return [
        {
            "master": shard.master,
            "exp_avg": child.optimizer.state[param]["exp_avg"],
            "exp_avg_sq": child.optimizer.state[param]["exp_avg_sq"],
        }
        for param, (_, shard) in zip(child.masters, child.shards)
    ]


def test_host_step_matches_cpu_adamw_reference():
    ddp, optimizer = _build(True)
    child = next(c for c in optimizer.chained_optimizers if isinstance(c, HostTableOptimizer))
    references = []
    for _, shard in child.shards:
        shard.grad.normal_()
        shard.touched.fill_(True)
        master = shard.master.clone().requires_grad_()
        master.grad = shard.grad.clone()
        reference = torch.optim.AdamW(
            [master], lr=LR, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.1, fused=True
        )
        reference.step()
        references.append(master.detach())

    assert child.step_with_ready_grads()

    for (_, shard), reference in zip(child.shards, references):
        assert torch.equal(shard.master, reference)
        assert torch.equal(shard.weight, reference.to(torch.bfloat16))


def test_host_tables_match_pr2_offload_path():
    batches = _batches(steps=5, micro_batches=2)
    gpu_ddp, gpu_optimizer = _build(False)
    host_ddp, host_optimizer = _build(True)

    gpu_results = _train(gpu_ddp, gpu_optimizer, batches)
    host_results = _train(host_ddp, host_optimizer, batches)

    assert all(result[0] for result in gpu_results + host_results)
    gpu_tables = gpu_ddp.module.embedding.tables
    host_tables = host_ddp.module.embedding.tables
    for gpu_table, host_table in zip(gpu_tables, host_tables):
        assert torch.equal(host_table.host_table_shard.weight, gpu_table.weight.detach().cpu())
    for gpu_state, host_state in zip(
        _gpu_table_state(gpu_ddp, gpu_optimizer), _host_table_state(host_optimizer)
    ):
        for key in ("master", "exp_avg", "exp_avg_sq"):
            assert torch.equal(host_state[key], gpu_state[key]), key
    assert torch.equal(host_ddp.module.proj.weight, gpu_ddp.module.proj.weight)


def test_host_tables_clipped_within_tolerance():
    batches = _batches(steps=3, micro_batches=2)
    gpu_ddp, gpu_optimizer = _build(False, clip_grad=1e-3)
    host_ddp, host_optimizer = _build(True, clip_grad=1e-3)

    gpu_results = _train(gpu_ddp, gpu_optimizer, batches)
    host_results = _train(host_ddp, host_optimizer, batches)

    for (_, gpu_norm, _), (_, host_norm, _) in zip(gpu_results, host_results):
        assert float(gpu_norm) > 1e-3  # clipping is active
        assert float(host_norm) == pytest.approx(float(gpu_norm), rel=1e-6)
    for gpu_state, host_state in zip(
        _gpu_table_state(gpu_ddp, gpu_optimizer), _host_table_state(host_optimizer)
    ):
        torch.testing.assert_close(host_state["master"], gpu_state["master"], rtol=1e-5, atol=0)


def test_skipped_step_changes_nothing():
    ddp, optimizer = _build(True, grad_norm_skip_threshold=1e-9)
    child = next(c for c in optimizer.chained_optimizers if isinstance(c, HostTableOptimizer))
    before = [(s.weight.clone(), s.master.clone()) for _, s in child.shards]

    ((success, _, _),) = _train(ddp, optimizer, _batches(steps=1, micro_batches=1))

    assert not success
    for (weight, master), (_, shard) in zip(before, child.shards):
        assert torch.equal(shard.weight, weight) and torch.equal(shard.master, master)
    assert all(int(child.optimizer.state[param]["step"]) == 0 for param in child.masters)


def test_scheduler_sets_host_group_lr():
    _, optimizer = _build(True)
    scheduler = OptimizerParamScheduler(
        optimizer,
        init_lr=0.0,
        max_lr=LR,
        min_lr=LR / 10,
        lr_warmup_steps=0,
        lr_decay_steps=10,
        lr_decay_style="constant",
        start_wd=0.1,
        end_wd=0.1,
        wd_incr_steps=10,
        wd_incr_style="constant",
    )
    scheduler.step(1)

    child = next(c for c in optimizer.chained_optimizers if isinstance(c, HostTableOptimizer))
    assert {group["lr"] for group in child.param_groups} == {LR * 5}
    assert {group["weight_decay"] for group in child.param_groups} == {0.0}


def test_count_zeros_counts_host_grads():
    _, optimizer = _build(True, log_num_zeros_in_grad=True)
    child = next(c for c in optimizer.chained_optimizers if isinstance(c, HostTableOptimizer))
    for _, shard in child.shards:
        shard.grad[2, :3] = 1.0
        shard.touched[2] = True

    # Every EP rank marks three entries of its shard of each table.
    assert child.count_zeros() == sum(TABLE_SIZES) * DIM - 2 * 3 * Utils.world_size


@pytest.mark.parametrize(
    "overrides", [{"optimizer": "sgd"}, {"decoupled_weight_decay": False}], ids=["sgd", "adam-l2"]
)
def test_host_tables_require_adamw(overrides):
    with pytest.raises(ValueError, match="host tables"):
        _build(True, optimizer_cpu_offload=False, use_precision_aware_optimizer=False, **overrides)


def test_params_norm_includes_host_tables(run_config):
    from megatron.training.utils.common_utils import calc_params_l2_norm

    ddp, _ = _build(True)
    with torch.no_grad():
        ddp.module.proj.weight.zero_()
    for table in ddp.module.embedding.tables:
        table.host_table_shard.master.fill_(2.0)

    assert calc_params_l2_norm([ddp]) == pytest.approx(2.0 * (sum(TABLE_SIZES) * DIM) ** 0.5)


def _host_child(optimizer):
    return next(c for c in optimizer.chained_optimizers if isinstance(c, HostTableOptimizer))


def test_nan_norm_leaves_host_grads_alone():
    # clip_grad_by_total_norm_fp32 skips scaling when the norm is NaN (nan < 1.0 is False).
    _, optimizer = _build(True)
    child = _host_child(optimizer)
    for _, shard in child.shards:
        shard.grad[0] = 1.0
        shard.touched[0] = True

    child.clip_with_total_norm(float("nan"), 1.0)

    assert all(
        torch.equal(shard.grad[0], torch.ones_like(shard.grad[0])) for _, shard in child.shards
    )


def test_moments_exist_before_the_first_step():
    # Allocated at startup, so a host that cannot hold them fails there, not at step 1.
    _, optimizer = _build(True)
    for state, (_, shard) in zip(_host_table_state(optimizer), _host_child(optimizer).shards):
        for key in ("exp_avg", "exp_avg_sq"):
            assert state[key].shape == shard.master.shape and not state[key].any()


def test_step_uses_the_configured_cpu_threads():
    _, optimizer = _build(True, optimizer_cpu_num_threads=3)
    child = _host_child(optimizer)
    seen, step = [], child.optimizer.step

    def recording_step(*args, **kwargs):
        seen.append(torch.get_num_threads())
        return step(*args, **kwargs)

    child.optimizer.step = recording_step
    before = torch.get_num_threads()
    child.step_with_ready_grads()

    assert seen == [3] and torch.get_num_threads() == before
