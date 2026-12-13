"""Time the host-table path of one EP rank with the real per-micro-batch request sizes.

A rank owns rows/EP of each 10M-row table (x8: 1.25M rows, x4: 2.5M) x 128, BF16, and
receives 8192 row requests per table per micro-batch (EP GPUs x 8192 tokens / EP owners).
TABLES of the 16 tables run; per-table costs are scaled by 16 / TABLES. The row passes run
with --threads threads, as the PR runs them (shard.cpu_num_threads). All ranks start at
--start-at.
"""
import argparse
import json
import statistics
import time

import torch

from megatron.core.models.engram.host_table import HostGather, HostTableShard

parser = argparse.ArgumentParser()
parser.add_argument("--rows", type=int, default=1_250_000)
parser.add_argument("--micro", type=int, default=32)
parser.add_argument("--dist", choices=("uniform", "zipf"), default="uniform")
parser.add_argument("--threads", type=int, required=True)
parser.add_argument("--start-at", type=float, required=True)
args = parser.parse_args()

TABLES, DIM, REQ, WARMUP = 4, 128, 8192, 5
torch.set_num_threads(args.threads)
generator = torch.Generator().manual_seed(0)
shards = []
for _ in range(TABLES):
    shard = HostTableShard(args.rows, DIM, torch.bfloat16, trainable=True)
    shard.cpu_num_threads = args.threads
    shard.copy_weight_(torch.randn(args.rows, DIM, generator=generator).to(torch.bfloat16))
    shards.append(shard)


def ids():
    if args.dist == "zipf":  # skewed n-gram frequencies: many repeats
        r = torch.distributions.Pareto(1.0, 1.1).sample((REQ,)).long() - 1
        return (r % args.rows).cuda()
    return torch.randint(0, args.rows, (REQ,), generator=generator).cuda()


anchor = torch.empty(0, device="cuda", requires_grad=True)
time.sleep(max(0.0, args.start_at - time.time()))
started = time.time()
fwd, bwd = [], []
for m in range(args.micro + WARMUP):
    batch = [ids() for _ in shards]
    upstream = [torch.randn(REQ, DIM, device="cuda", dtype=torch.bfloat16) for _ in shards]
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    outs = [HostGather.apply(anchor, i, s) for i, s in zip(batch, shards)]
    torch.cuda.synchronize()
    t1 = time.perf_counter()
    torch.autograd.backward(outs, upstream)
    torch.cuda.synchronize()
    t2 = time.perf_counter()
    if m >= WARMUP:
        fwd.append(t1 - t0)
        bwd.append(t2 - t1)
    else:
        for s in shards:
            s.zero_grad_()

touched = sum(int(s.touched.sum()) for s in shards) / (TABLES * args.rows)


def timed(fn, reps=3):
    times = []
    for _ in range(reps):
        t = time.perf_counter()
        fn()
        times.append(time.perf_counter() - t)
    return statistics.median(times)


k = 16 / TABLES
passes = {
    "nan_check": timed(lambda: [torch.isfinite(s.grad_norm()) for s in shards]),
    "scale": timed(lambda: [s.scale_grad_(1.0) for s in shards]),  # DDP: once (twice if clipping)
    "norm": timed(lambda: [s.grad_sum_of_squares() for s in shards]),
    "zero": timed(lambda: [s.zero_grad_() for s in shards], reps=1),
}
print(
    json.dumps(
        {
            "dist": args.dist,
            "rows_per_table": args.rows,
            "micro_batches": args.micro,
            "threads": torch.get_num_threads(),
            "start": started,
            "end": time.time(),
            "fwd_ms_per_micro_16tables_median": 1e3 * statistics.median(fwd) * k,
            "bwd_ms_per_micro_16tables_median": 1e3 * statistics.median(bwd) * k,
            "fwd_ms_reps": [1e3 * t * k for t in fwd],
            "bwd_ms_reps": [1e3 * t * k for t in bwd],
            "touched_fraction_per_step": touched,
            "per_step_ms_16tables_median": {name: 1e3 * t * k for name, t in passes.items()},
        }
    )
)
