"""Does the host-table AdamW hide behind the next step, or does it slow the GPU? One EP rank.

Each step runs --micro micro-batches. A micro-batch is the real host-table path of every table
(row gather into pinned memory + H2D, GPU duplicate reduction + D2H + host accumulation) around a
fixed GPU matmul workload calibrated to --gpu-ms, standing in for the model. Three modes:
  none      no table update at all;
  after     the dense AdamW of every table (+ BF16 rounding) after the step, as slice 1 runs it;
  deferred  the real deferred update (host_workers): every row pending at accept, a worker
            thread updating chunks during the next step, gathers updating their rows first.
Reported per mode (medians over --steps steps after one warm-up step): step wall time, GPU
workload time per micro-batch (its growth from none to overlap is the slowdown that host-memory
traffic causes), the AdamW time, the time the next accept waits for the update, the rows the
gathers updated themselves, and host-path times.
Ranks run independently; each mode starts at --start-at + mode index x --mode-seconds.
"""
import argparse
import json
import statistics
import time

import torch

from megatron.core.models.engram import host_workers
from megatron.core.models.engram.host_table import HostGather, HostTableShard, host_zeros
from megatron.core.optimizer.host_table_optimizer import AdamWStep

parser = argparse.ArgumentParser()
parser.add_argument("--rows", type=int, default=1_250_000, help="local rows per table")
parser.add_argument("--tables", type=int, default=16)
parser.add_argument("--ranks", type=int, default=8, help="processes sharing this node's RAM")
parser.add_argument("--micro", type=int, default=32)
parser.add_argument("--gpu-ms", type=float, default=450.0)
parser.add_argument("--steps", type=int, default=3)
parser.add_argument("--threads", type=int, required=True)
parser.add_argument("--update-threads", type=int, default=None)
parser.add_argument("--start-at", type=float, required=True)
parser.add_argument("--mode-seconds", type=float, default=None)
args = parser.parse_args()

DIM, REQ, BYTES_PER_PARAM = 128, 8192, 18  # weight 2, master 4, grad 4, moments 8
torch.set_num_threads(args.threads)
update_threads = args.update_threads or args.threads

# Fewer tables when this rank's share of the node's RAM cannot hold them; costs scale back up.
with open("/proc/meminfo") as meminfo:
    available = next(int(l.split()[1]) * 1024 for l in meminfo if l.startswith("MemAvailable"))
per_table = args.rows * DIM * BYTES_PER_PARAM
tables = max(1, min(args.tables, int(0.8 * available / args.ranks // per_table)))
scale = args.tables / tables

generator = torch.Generator().manual_seed(0)
shards = []
for _ in range(tables):
    shard = HostTableShard(args.rows, DIM, torch.bfloat16, trainable=True, deferred_update=True)
    shard.cpu_num_threads = args.threads
    shard.copy_weight_(torch.randn(args.rows, DIM, generator=generator).to(torch.bfloat16))
    shards.append(shard)
masters = [torch.nn.Parameter(shard.master) for shard in shards]
optimizer = torch.optim.AdamW(masters, lr=1e-4, weight_decay=0.0, fused=True)
for master in masters:
    optimizer.state[master] = {
        "step": torch.tensor(0.0),
        "exp_avg": host_zeros(tuple(master.shape), torch.float32),
        "exp_avg_sq": host_zeros(tuple(master.shape), torch.float32),
    }


host_workers._UPDATE_WORKER.num_threads = update_threads
accepted = [0]


def accept_deferred():
    """What HostTableOptimizer does at accept with the deferred update; returns the wait (s)."""
    worker = host_workers._UPDATE_WORKER
    started = time.perf_counter()
    worker.wait("the next optimizer step")
    waited = time.perf_counter() - started
    accepted[0] += 1
    hp = AdamWStep(
        lr=1e-4, beta1=0.9, beta2=0.999, eps=1e-8, weight_decay=0.0, step=float(accepted[0])
    )
    for master, shard in zip(masters, shards):
        state = optimizer.state[master]
        shard.begin_update_(state["exp_avg"], state["exp_avg_sq"], hp)
    worker.start(host_workers.UpdateJob(shards, accepted[0]))
    return waited


def update():
    """Slice 1's host step: dense fused AdamW over every table, then round into the weight."""
    for master, shard in zip(masters, shards):
        master.grad = shard.grad
    optimizer.step()
    for master, shard in zip(masters, shards):
        master.grad = None
        shard.weight.copy_(shard.master)


# GPU stand-in for the model: bf16 matmuls, calibrated to --gpu-ms per micro-batch.
a = torch.randn(8192, 8192, device="cuda", dtype=torch.bfloat16)
b = torch.randn(8192, 8192, device="cuda", dtype=torch.bfloat16)
for _ in range(5):
    a @ b
start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
start.record()
for _ in range(50):
    a @ b
end.record()
end.synchronize()
matmuls = max(1, round(args.gpu_ms / (start.elapsed_time(end) / 50)))
anchor = torch.empty(0, device="cuda", requires_grad=True)


def ids():
    return torch.randint(0, args.rows, (REQ,), generator=generator).cuda()


def step(mode):
    """One step; returns wall time, GPU workload ms per micro-batch, host-path ms, AdamW s."""
    update_time = [0.0]

    def side():
        torch.set_num_threads(update_threads)
        with torch.no_grad():
            t = time.perf_counter()
            update()
            update_time[0] = time.perf_counter() - t

    for shard in shards:
        shard.zero_grad_()
    forced_before = host_workers._UPDATE_WORKER.stats().get("forced_rows", 0)
    torch.cuda.synchronize()
    t_step = time.perf_counter()
    accept_wait = 0.0
    gpu_ms, fwd_ms, bwd_ms = [], [], []
    for _ in range(args.micro):
        batch = [ids() for _ in shards]
        upstream = [torch.randn(REQ, DIM, device="cuda", dtype=torch.bfloat16) for _ in shards]
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        outs = [HostGather.apply(anchor, i, s) for i, s in zip(batch, shards)]
        torch.cuda.synchronize()
        t1 = time.perf_counter()
        start.record()
        for _ in range(matmuls):
            a @ b
        end.record()
        torch.autograd.backward(outs, upstream)
        torch.cuda.synchronize()
        t2 = time.perf_counter()
        gpu_ms.append(start.elapsed_time(end))
        fwd_ms.append(1e3 * (t1 - t0) * scale)
        bwd_ms.append((1e3 * (t2 - t1) - start.elapsed_time(end)) * scale)
    if mode == "after":
        side()
    if mode in ("deferred", "overlapped"):
        accept_wait = accept_deferred()
    wall = time.perf_counter() - t_step
    # Scale the table work back to --tables; the GPU workload is already full size.
    host = (wall - sum(gpu_ms) / 1e3) * scale
    return {
        "wall_s": sum(gpu_ms) / 1e3 + host if scale != 1 else wall,
        "gpu_ms_per_micro": statistics.median(gpu_ms),
        "fwd_ms_per_micro": statistics.median(fwd_ms),
        "bwd_ms_per_micro": statistics.median(bwd_ms),
        "update_s": update_time[0] * scale,
        "accept_wait_s": accept_wait * scale,
        "forced_rows_per_table": (
            host_workers._UPDATE_WORKER.stats().get("forced_rows", 0) - forced_before
        ) / tables,
    }


mode_seconds = args.mode_seconds or (args.steps + 1) * args.micro * args.gpu_ms * 2.5 / 1e3 + 60
result = {
    "tables_run": tables,  # below "tables": costs scaled up, contention underestimated
    "tables": args.tables,
    "rows_per_table": args.rows,
    "micro_batches": args.micro,
    "matmuls_per_micro": matmuls,
    "threads": args.threads,
    "update_threads": update_threads,
    "modes": {},
}
MODES = ("none", "after", "deferred", "overlapped")
for index, mode in enumerate(MODES):
    time.sleep(max(0.0, args.start_at + index * mode_seconds - time.time()))
    # overlapped: the deferred update plus the backward's additions on the accumulator thread.
    for shard in shards:
        shard.async_accumulate = mode == "overlapped"
    began = time.time()
    runs = [step(mode) for _ in range(args.steps + 1)][1:]
    host_workers._UPDATE_WORKER.wait("the end of the mode")
    result["modes"][mode] = {
        "start": began,
        **{key: statistics.median(run[key] for run in runs) for key in runs[0]},
        "wall_s_reps": [run["wall_s"] for run in runs],
    }
none, after, deferred, overlapped = (result["modes"][m] for m in MODES)
update_alone = after["update_s"]
result["exposed_update_s"] = {
    "after": after["wall_s"] - none["wall_s"],
    "deferred": deferred["wall_s"] - none["wall_s"],
}
# Below zero: the step is shorter than with no update at all (the additions left the backward).
result["overlapped_vs_none_s"] = overlapped["wall_s"] - none["wall_s"]
result["bwd_ms_saved_per_micro"] = none["bwd_ms_per_micro"] - overlapped["bwd_ms_per_micro"]
result["hidden_fraction"] = (
    1 - result["exposed_update_s"]["deferred"] / update_alone if update_alone else None
)
result["gpu_slowdown"] = deferred["gpu_ms_per_micro"] / none["gpu_ms_per_micro"] - 1
print(json.dumps(result))
