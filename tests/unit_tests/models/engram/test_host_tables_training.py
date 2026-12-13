# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Training with Engram host tables matches the GPU tables with CPU-offloaded optimizer state."""

import collections

import pytest
import torch

from megatron.core import parallel_state
from megatron.core.distributed import DistributedDataParallel, DistributedDataParallelConfig
from megatron.core.models.engram.distributed_embedding import EPShardedMultiTableEmbedding
from megatron.core.models.engram.host_table import HostTableShard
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

from ._test_utils import make_module_config, mapped_in_forked_child

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")

# At least three rows per EP rank at 8 ranks; the local sizes of the two tables differ at 1, 2,
# 4 and 8 ranks, so their optimizer states are told apart by size.
TABLE_SIZES = (41, 97)
DIM = 8
LR = 1e-2


class _Toy(MegatronModule):
    def __init__(self, host_tables, deferred_update=True, async_accumulate=True):
        config = make_module_config(dtype=torch.bfloat16, deterministic_mode=True)
        super().__init__(config=config)
        torch.manual_seed(1234)
        self.embedding = EPShardedMultiTableEmbedding(
            config=config,
            table_sizes=TABLE_SIZES,
            embedding_dim=DIM,
            init_method=config.init_method,
            host_tables=host_tables,
            host_tables_deferred_update=deferred_update,
            host_tables_async_accumulate=async_accumulate,
            ep_group=parallel_state.get_expert_model_parallel_group(),
        )
        # Large enough that every data-parallel rank owns part of it at 8 ranks, as in a real
        # model; a rank without a dense shard decides skips and steps differently.
        self.proj = torch.nn.Linear(DIM, 128, bias=False, dtype=torch.bfloat16)
        # Another expert-parallel parameter, as the MoE layers of a real model: with host
        # tables it stays in the expert member, which the tables leave.
        self.expert = torch.nn.Linear(DIM, 8, bias=False, dtype=torch.bfloat16)
        self.expert.weight.allreduce = False

    def forward(self, ids):
        hidden = self.embedding(ids)
        return self.proj(hidden).float().sum() + self.expert(hidden).float().sum()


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


def _build(
    host_tables, ddp_overrides=None, deferred_update=True, async_accumulate=True, **config_overrides
):
    torch.manual_seed(0)
    model = _Toy(host_tables, deferred_update, async_accumulate).cuda()
    ddp = DistributedDataParallel(
        TransformerConfig(num_attention_heads=1, num_layers=1),
        # FP32 gradient accumulation, the training default for BF16 (without --grad-reduce-in-bf16).
        DistributedDataParallelConfig(
            use_distributed_optimizer=True, grad_reduce_in_fp32=True, **(ddp_overrides or {})
        ),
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
                states.setdefault(param.numel(), []).append(state)
    result = []
    for table in ddp.module.embedding.tables:
        rows = table.weight.shape[0]  # this EP rank's rows
        (state,) = states[rows * DIM]  # exactly one state of this size
        result.append(
            {
                "master": state["master_param"].reshape(rows, DIM),
                "exp_avg": state["exp_avg"].reshape(rows, DIM).cpu(),
                "exp_avg_sq": state["exp_avg_sq"].reshape(rows, DIM).cpu(),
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
        row_grad = torch.zeros(1, DIM)
        row_grad[0, :3] = 1.0
        shard.accumulate_(torch.tensor([2]), row_grad)

    # Every EP rank marks three entries of its shard of each table.
    assert child.count_zeros() == sum(TABLE_SIZES) * DIM - len(TABLE_SIZES) * 3 * Utils.world_size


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
        ddp.module.expert.weight.zero_()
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
    assert all(shard.cpu_num_threads == 3 for _, shard in child.shards)


def test_host_member_alone_skips_a_step_above_the_threshold():
    # The skip must not depend on another member owning a dense shard on this rank.
    torch.manual_seed(0)
    model = _Toy(True).cuda()
    model.proj.weight.requires_grad_(False)
    model.expert.weight.requires_grad_(False)
    ddp = DistributedDataParallel(
        TransformerConfig(num_attention_heads=1, num_layers=1),
        DistributedDataParallelConfig(use_distributed_optimizer=True, grad_reduce_in_fp32=True),
        model,
    )
    config = _optimizer_config(grad_norm_skip_threshold=1e-9)
    optimizer = get_megatron_optimizer(
        config, [ddp], config_overrides=get_engram_config_overrides(config)
    )
    child = _host_child(optimizer)
    before = [s.weight.clone() for _, s in child.shards]

    ((success, _, _),) = _train(ddp, optimizer, _batches(steps=1, micro_batches=1))

    assert not success
    assert all(torch.equal(s.weight, w) for w, (_, s) in zip(before, child.shards))


def test_dsa_indexer_clipping_is_rejected():
    # Its split norms leave out the host gradients.
    with pytest.raises(ValueError, match="dsa_indexer_clip_grad"):
        _build(True, dsa_indexer_clip_grad=1.0)


class _OtherSize:
    def __init__(self, group, size):
        self._group, self._size = group, size

    def size(self):
        return self._size

    def __getattr__(self, name):
        return getattr(self._group, name)


def test_ep_group_must_span_every_rank():
    # Pipeline stages or data-parallel replicas outside the EP group would clip with
    # different norms and update replicated rows independently.
    torch.manual_seed(0)
    model = _Toy(True).cuda()
    ddp = DistributedDataParallel(
        TransformerConfig(num_attention_heads=1, num_layers=1),
        DistributedDataParallelConfig(use_distributed_optimizer=True, grad_reduce_in_fp32=True),
        model,
    )
    for table in model.embedding.tables:
        table.ep_group = _OtherSize(table.ep_group, Utils.world_size + 1)
    config = _optimizer_config()
    with pytest.raises(ValueError, match="every rank"):
        get_megatron_optimizer(config, [ddp], config_overrides=get_engram_config_overrides(config))


def test_step_flushes_subnormal_moments():
    # Moments of rows idle for hundreds of steps decay into subnormals, which slow the CPU
    # AdamW several times over; every 100th host step flushes them to zero.
    _, optimizer = _build(True)
    child = _host_child(optimizer)
    for master in child.masters:
        state = child.optimizer.state[master]
        state["step"].fill_(99)
        state["exp_avg"].fill_(1e-41)
        state["exp_avg_sq"].fill_(1e-41)

    child.step_with_ready_grads()

    for master in child.masters:
        state = child.optimizer.state[master]
        assert not state["exp_avg"].any() and not state["exp_avg_sq"].any()


def test_forked_children_do_not_inherit_host_moments():
    _, optimizer = _build(True)
    child = _host_child(optimizer)
    states = [child.optimizer.state[master] for master in child.masters]
    assert not mapped_in_forked_child([s[key] for s in states for key in ("exp_avg", "exp_avg_sq")])


def test_flush_keeps_normal_moments():
    # Only subnormals go, whatever the betas: a zeroed second moment beside a kept first one
    # would blow up that row's next update.
    _, optimizer = _build(True, adam_beta1=0.5)
    child = _host_child(optimizer)
    for master in child.masters:
        state = child.optimizer.state[master]
        state["step"].fill_(99)
        state["exp_avg"].fill_(1e-20)
        state["exp_avg_sq"].fill_(1e-20)

    child.step_with_ready_grads()

    for master in child.masters:
        state = child.optimizer.state[master]
        assert state["exp_avg"].all() and state["exp_avg_sq"].all()


def test_touched_rows_found_once_per_step(monkeypatch):
    # The NaN check, the DDP and per-token scaling, the norm, clipping, zero counting, the step
    # and both zeroings of the next step share one scan of the touched rows per shard.
    calls = collections.Counter()
    original = HostTableShard._find_touched_rows

    def counting(self):
        calls[id(self)] += 1
        return original(self)

    monkeypatch.setattr(HostTableShard, "_find_touched_rows", counting)
    ddp, optimizer = _build(
        True,
        ddp_overrides={"check_for_nan_in_grad": True},
        clip_grad=1e-3,
        log_num_zeros_in_grad=True,
    )
    ddp.zero_grad_buffer()
    optimizer.zero_grad()
    for ids in _batches(1, 2)[0]:
        ddp(ids).backward()
    ddp.finish_grad_sync()
    ddp.scale_gradients(torch.tensor(0.5, device="cuda"))
    assert optimizer.step()[0]
    ddp.zero_grad_buffer()
    optimizer.zero_grad()

    assert sorted(calls.values()) == [1] * len(TABLE_SIZES)


@pytest.mark.parametrize("dim", [16, 128])
@pytest.mark.parametrize("threads", [1, 3, 14])
def test_row_subset_adamw_matches_dense(threads, dim):
    # The deferred update applies a step to row chunks and to the rows a gather needs first;
    # together they must give the dense fused AdamW bit for bit.
    from megatron.core.optimizer.host_table_optimizer import AdamWStep, adamw_rows_

    previous = torch.get_num_threads()
    torch.set_num_threads(threads)
    try:
        rows, generator = 4097, torch.Generator().manual_seed(3)
        shard = HostTableShard(rows, dim, torch.bfloat16, trainable=True, pin_staging=False)
        shard.master.copy_(torch.randn(rows, dim, generator=generator))
        shard.round_master_to_weight_()
        exp_avg, exp_avg_sq = torch.zeros(rows, dim), torch.zeros(rows, dim)
        reference = torch.nn.Parameter(shard.master.clone())
        optimizer = torch.optim.AdamW(
            [reference], lr=LR, betas=(0.9, 0.95), eps=1e-8, weight_decay=0.1, fused=True
        )
        for step in range(1, 6):
            grad = torch.randn(rows, dim, generator=generator)
            grad *= torch.rand(rows, 1, generator=generator) < 0.3
            shard.grad.copy_(grad)
            reference.grad = grad.clone()
            optimizer.step()
            hp = AdamWStep(
                lr=LR,
                beta1=0.9,
                beta2=0.95,
                eps=1e-8,
                weight_decay=0.1,
                step=float(step),
                flush_subnormals=False,
            )
            rest = 1366 + torch.randperm(rows - 1366, generator=generator)
            adamw_rows_(shard, exp_avg, exp_avg_sq, slice(0, 1366), hp)
            adamw_rows_(shard, exp_avg, exp_avg_sq, rest[: len(rest) // 2], hp)
            adamw_rows_(shard, exp_avg, exp_avg_sq, rest[len(rest) // 2 :], hp)
            assert not shard.grad.any()
    finally:
        torch.set_num_threads(previous)

    state = optimizer.state[reference]
    assert torch.equal(shard.master, reference.detach())
    assert torch.equal(exp_avg, state["exp_avg"]) and torch.equal(exp_avg_sq, state["exp_avg_sq"])
    assert torch.equal(shard.weight, reference.detach().to(torch.bfloat16))


def test_row_subset_adamw_flushes_subnormals():
    from megatron.core.optimizer.host_table_optimizer import AdamWStep, adamw_rows_

    shard = HostTableShard(20, 16, torch.bfloat16, trainable=True, pin_staging=False)
    exp_avg, exp_avg_sq = torch.full((20, 16), 1e-41), torch.full((20, 16), 1e-41)
    exp_avg[10:], exp_avg_sq[10:] = 1e-20, 1e-20
    hp = AdamWStep(
        lr=LR, beta1=0.9, beta2=0.95, eps=1e-8, weight_decay=0.0, step=100.0, flush_subnormals=True
    )

    adamw_rows_(shard, exp_avg, exp_avg_sq, torch.arange(20), hp)

    assert not exp_avg[:10].any() and not exp_avg_sq[:10].any()
    assert exp_avg[10:].all() and exp_avg_sq[10:].all()
