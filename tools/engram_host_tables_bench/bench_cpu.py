"""CPU microbenchmarks of one rank: memory bandwidth and the dense host-table AdamW.

All ranks of a run start each phase at the same wall-clock time (--start-at) and repeat it
for --duration seconds, so the phases really run concurrently; the median and every repeat
are reported. Phases: copy and triad bandwidth, fused AdamW with normal moments, fused AdamW
with subnormal moments (idle rows; the PR flushes them every 100 steps), BF16 rounding.
"""
import argparse
import json
import os
import statistics
import time

import torch

from megatron.core.models.engram.host_table import host_zeros  # the PR's host memory

parser = argparse.ArgumentParser()
parser.add_argument("--threads", type=int, required=True)
parser.add_argument("--start-at", type=float, required=True, help="epoch seconds")
parser.add_argument("--duration", type=float, default=20.0)
parser.add_argument("--params", type=int, default=256 * 2**20)
args = parser.parse_args()

torch.set_num_threads(args.threads)
n = args.params
master = torch.nn.Parameter(host_zeros((n,), torch.float32))
master.grad = host_zeros((n,), torch.float32)
with torch.no_grad():
    master.normal_()
    master.grad.normal_(std=1e-3)
weight = host_zeros((n,), torch.bfloat16)
other = host_zeros((n,), torch.float32)
optimizer = torch.optim.AdamW([master], lr=1e-3, weight_decay=0.1, fused=True)
optimizer.state[master] = {  # as build_host_table_optimizer allocates them
    "step": torch.tensor(0.0),
    "exp_avg": host_zeros((n,), torch.float32),
    "exp_avg_sq": host_zeros((n,), torch.float32),
}
optimizer.step()
state = optimizer.state[master]


def subnormal_setup():
    master.grad.zero_()
    state["exp_avg"].fill_(1e-41)
    state["exp_avg_sq"].fill_(1e-41)


phases = [
    ("copy", None, lambda: other.copy_(master.detach()), 8),  # bytes moved per element
    ("triad", None, lambda: torch.add(other, master.grad, alpha=0.5, out=weight), 10),
    ("adamw", None, optimizer.step, 28),
    ("adamw_subnormal", subnormal_setup, optimizer.step, 28),
    ("round", None, lambda: weight.copy_(master.detach()), 6),
]
slot = args.duration + 5.0
result = {
    "threads_requested": args.threads,
    "threads_torch": torch.get_num_threads(),
    "affinity_cpus": len(os.sched_getaffinity(0)),
    "omp_env": {k: v for k, v in os.environ.items() if k.startswith(("OMP_", "MKL_"))},
    "params": n,
    "phases": {},
}
for index, (name, setup, fn, bytes_per_element) in enumerate(phases):
    if setup is not None:
        setup()
    begin = args.start_at + index * slot
    time.sleep(max(0.0, begin - time.time()))
    started, reps = time.time(), []
    while time.time() - started < args.duration or len(reps) < 3:
        t = time.perf_counter()
        fn()
        reps.append(time.perf_counter() - t)
    median = statistics.median(reps)
    result["phases"][name] = {
        "start": started,
        "end": time.time(),
        "median_s": median,
        "reps_s": reps,
        "GBps_median": bytes_per_element * n / median / 1e9,
        "s_per_Gparam_median": median / n * 1e9,
    }
print(json.dumps(result))
