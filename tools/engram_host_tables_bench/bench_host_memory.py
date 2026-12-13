"""Peak host memory of Engram host tables through one step, a dist-ckpt save and a load.

Run with torchrun, one process per GPU; EP spans every rank (the only layout host tables allow).
Builds --tables tables of --rows global rows x 128 (BF16) with --engram-host-tables semantics,
takes one optimizer step, saves model + optimizer state (fully_reshardable) to --ckpt-dir, and
loads it back. A sampler records this process's RSS and the node's MemAvailable every 0.5 s.
Rank 0 skips everything (and says why) when the node cannot hold the expected peak or the
disk cannot hold the checkpoint. Prints one JSON line per rank.
"""
import argparse
import json
import os
import shutil
import threading
import time

import torch

from megatron.core import parallel_state
from megatron.core.dist_checkpointing import load, save
from megatron.core.distributed import DistributedDataParallel, DistributedDataParallelConfig
from megatron.core.models.engram.distributed_embedding import EPShardedMultiTableEmbedding
from megatron.core.optimizer import (
    OptimizerConfig,
    get_engram_config_overrides,
    get_megatron_optimizer,
)
from megatron.core.transformer import TransformerConfig
from megatron.core.transformer.module import MegatronModule
from tests.unit_tests.models.engram._test_utils import make_module_config

parser = argparse.ArgumentParser()
parser.add_argument("--rows", type=int, default=10_000_000, help="global rows per table")
parser.add_argument("--tables", type=int, default=16)
parser.add_argument("--ckpt-dir", default="/tmp/engram_host_memory_ckpt")
args = parser.parse_args()

DIM = 128
torch.distributed.init_process_group("nccl")
rank, world = torch.distributed.get_rank(), torch.distributed.get_world_size()
torch.cuda.set_device(int(os.environ.get("LOCAL_RANK", 0)))
params = args.rows * args.tables * DIM
# 18 B/param resident, +4 B/param load target, ~10% allocator and dist-ckpt overhead.
expected_peak = int(params * 22 * 1.1)
checkpoint_bytes = params * 14  # weight 2 + main copy 4 + two moments 8


def meminfo(key):
    with open("/proc/meminfo") as f:
        return next(int(l.split()[1]) * 1024 for l in f if l.startswith(key))


reason = None
if rank == 0:
    os.makedirs(args.ckpt_dir, exist_ok=True)
    if meminfo("MemAvailable") < expected_peak:
        reason = f"MemAvailable {meminfo('MemAvailable') / 2**30:.0f} GiB < expected peak {expected_peak / 2**30:.0f} GiB"
    elif shutil.disk_usage(args.ckpt_dir).free < checkpoint_bytes * 1.1:
        reason = f"{args.ckpt_dir} has {shutil.disk_usage(args.ckpt_dir).free / 2**30:.0f} GiB free < checkpoint {checkpoint_bytes / 2**30:.0f} GiB"
reasons = [reason]
torch.distributed.broadcast_object_list(reasons, src=0)
if reasons[0] is not None:
    print(json.dumps({"rank": rank, "skipped": reasons[0]}))
    torch.distributed.destroy_process_group()
    raise SystemExit(0)

samples, phase, stop = [], ["start"], threading.Event()


def sample():
    while not stop.is_set():
        with open("/proc/self/status") as f:
            rss = next(int(l.split()[1]) * 1024 for l in f if l.startswith("VmRSS"))
        samples.append((phase[0], time.time(), rss, meminfo("MemAvailable")))
        stop.wait(0.5)


threading.Thread(target=sample, daemon=True).start()
parallel_state.initialize_model_parallel(expert_model_parallel_size=world)


class Model(MegatronModule):
    def __init__(self):
        config = make_module_config(dtype=torch.bfloat16, deterministic_mode=True)
        super().__init__(config=config)
        self.embedding = EPShardedMultiTableEmbedding(
            config=config,
            table_sizes=(args.rows,) * args.tables,
            embedding_dim=DIM,
            init_method=config.init_method,
            host_tables=True,
            ep_group=parallel_state.get_expert_model_parallel_group(),
        )
        self.proj = torch.nn.Linear(DIM, 128, bias=False, dtype=torch.bfloat16)

    def forward(self, ids):
        return self.proj(self.embedding(ids)).float().sum()


phase[0] = "build"
ddp = DistributedDataParallel(
    TransformerConfig(num_attention_heads=1, num_layers=1),
    DistributedDataParallelConfig(use_distributed_optimizer=True, grad_reduce_in_fp32=True),
    Model().cuda(),
)
config = OptimizerConfig(
    optimizer="adam", lr=1e-4, weight_decay=0.0, bf16=True, use_distributed_optimizer=True,
    optimizer_cpu_offload=True, use_precision_aware_optimizer=True,
    optimizer_offload_fraction=0.0, clip_grad=1.0,
)
optimizer = get_megatron_optimizer(
    config, [ddp], config_overrides=get_engram_config_overrides(config, offload_optimizer_state=False)
)
phase[0] = "step"
ids = torch.randint(0, args.rows, (4, 2048, args.tables), device="cuda")
ddp.zero_grad_buffer()
optimizer.zero_grad()
ddp(ids).backward()
ddp.finish_grad_sync()
optimizer.step()
fully_reshardable = {"distrib_optim_sharding_type": "fully_reshardable", "chained_optim_avoid_prefix": True}
metadata = {"dp_cp_group": parallel_state.get_data_parallel_group(with_context_parallel=True)}
phase[0] = "save"
model_state = ddp.module.sharded_state_dict(metadata=metadata)
save({"model": model_state, "optimizer": optimizer.sharded_state_dict(model_state, metadata=fully_reshardable)}, args.ckpt_dir)
torch.distributed.barrier()
phase[0] = "load"
model_state = ddp.module.sharded_state_dict(metadata=metadata)
template = {"model": model_state, "optimizer": optimizer.sharded_state_dict(model_state, is_loading=True, metadata=fully_reshardable)}
loaded = load(template, args.ckpt_dir)
ddp.module.load_state_dict(loaded["model"])
optimizer.load_state_dict(loaded["optimizer"])
del loaded, template
phase[0] = "after_load"
time.sleep(1.0)
stop.set()
torch.distributed.barrier()
if rank == 0:
    shutil.rmtree(args.ckpt_dir, ignore_errors=True)

peaks = {}
for name, _, rss, available in samples:
    peak = peaks.setdefault(name, {"rss_gib": 0.0, "min_mem_available_gib": float("inf")})
    peak["rss_gib"] = max(peak["rss_gib"], rss / 2**30)
    peak["min_mem_available_gib"] = min(peak["min_mem_available_gib"], available / 2**30)
print(json.dumps({
    "rank": rank, "ranks": world, "params_total": params, "mem_total_gib": meminfo("MemTotal") / 2**30,
    "phases": peaks,
}))
torch.distributed.destroy_process_group()
