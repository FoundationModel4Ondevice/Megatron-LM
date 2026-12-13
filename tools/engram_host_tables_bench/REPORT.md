# Qwen4-35B-A3B + Engram host tables: step simulation (2026-12-12, revised after reviews)

Inputs: HF config (Qwen/Qwen4-35B-A3B, fetched 2026-12-12); 2M tokens/step, 8k sequences, one DGX H100
(8x H100 80GB, 2x Xeon 8480C, 2 TB). EP = GPUs (expert-DP 1, required by host tables).
Assumptions (not measured): effective memory bandwidth 70-80% of 307 GB/s per socket, MFU 20-35%, PCIe
25 GB/s per GPU. Host-path costs are per-rank costs measured on a desktop (WSL2, 4 threads). Activations,
logits (4-8 GB at 8k x 248k vocab), MTP, NCCL and distributed-optimizer buffers are NOT modelled: the "HBM
left" figures are an upper bound until a one-step HybridModel run measures them.

Model: experts 33.0B (41 MoE layers incl. MTP), dense 2.49B, Engram/PLE tables 20.48B (16 tables x ~10M rows
x 128, layer 2 only). One rank receives 8192 rows per table per micro-batch at x4 and x8.

## Measured host-table path (desktop, 4 threads, uniform ids = worst case)
- per micro-batch: forward gather 7.1 ms, backward (GPU reduce + D2H + index_add) 27.7 ms (16 tables)
- per step at x8 (19% rows touched): NaN check 0.38 s, scale 0.60 s, norm 0.83 s, zero 0.09 s. These were
  measured before the scratch-buffer fix (each pass then allocated ~115 MB per table; more than half of the
  time was page faults) and at 4 threads; production uses 14 (x8) or 28 (x4).
- Zipf ids (many repeats): ~0.05% rows touched, the passes cost ~6 ms each
- dense fused AdamW 0.64 s + BF16 rounding 0.16 s per 1e9 params; with subnormal moments (idle rows) AdamW
  is ~7x slower (this desktop, bench_cpu.py, 4 threads, 4M params: 0.65 -> 4.70 s/Gparam, saved in
  bench_cpu_desktop_subnormal_2026-12-12.json (not in this folder)); the PR now zeroes subnormal moments every 100 steps.

## Corrections in this revision
- The expert optimizer CPU update (synchronous HybridDeviceOptimizer step) is now part of every total;
  the earlier "2-4% at x8" left it out. It is the largest remaining term after the planned slices.
- No credit for a forward lookahead prefetch: at EP > 1 it would need the EP all-to-all from a worker
  thread, which the design rules out. Background accumulation hides only the backward accumulation.
- DDP scales the host gradient once per step (twice when clipping triggers).
- The CPU expert optimizer share also pays PCIe (grads down, params up: 6 B/param at 25 GB/s per GPU).
- "Fused passes" takes the cheaper of two dense passes and the touched-row passes.
- The earlier table that gave x4 the whole node's bandwidth is deleted (x4 = one socket).
- Checkpoint load now needs +4 B/param (FP32 main-copy target; moments load in place), not +12. The
  reused scratch buffer can hold up to 2x the touched gradient rows (counted).

## Results (sim_dgx.py)
```
== exposed host seconds per step (% of GPU step), expert optimizer CPU update included
host tables, expert opt 70% CPU at x8 / 100% at x4:
setup                 t_gpu | slice1 | fused passes | +bg accumulation | +deferred update
x8 bw430 mfu0.20   22.5 |  7.16s  32% |  5.64s  25% |  4.78s  21% |  3.21s  14%
x8 bw430 mfu0.35   12.9 |  7.16s  56% |  5.64s  44% |  4.78s  37% |  3.21s  25%
x8 bw491 mfu0.20   22.5 |  6.73s  30% |  5.16s  23% |  4.30s  19% |  2.93s  13%
x8 bw491 mfu0.35   12.9 |  6.73s  52% |  5.16s  40% |  4.30s  33% |  2.93s  23%
x4 bw215 mfu0.20   45.1 | 16.48s  37% | 13.43s  30% | 11.69s  26% |  8.50s  19%
x4 bw215 mfu0.35   25.8 | 16.48s  64% | 13.43s  52% | 11.69s  45% |  8.50s  33%
x4 bw246 mfu0.20   45.1 | 15.42s  34% | 12.28s  27% | 10.54s  23% |  7.75s  17%
x4 bw246 mfu0.35   25.8 | 15.42s  60% | 12.28s  48% | 10.54s  41% |  7.75s  30%

PR #2 (GPU tables, expert opt 100% CPU) vs host tables with the same HBM left:
x8 bw430: HBM left  17.2 GB | PR #2  5.84s | host tables (expert opt 53% CPU): slice1 6.57s, fused 5.04s, +bg 4.18s, +deferred 2.61s
x8 bw491: HBM left  17.2 GB | PR #2  5.31s | host tables (expert opt 53% CPU): slice1 6.19s, fused 4.62s, +bg 3.76s, +deferred 2.39s
x4 bw215: PR #2 does not fit (-26.6 GB left with the whole expert optimizer on the CPU)
x4 bw246: PR #2 does not fit (-26.6 GB left with the whole expert optimizer on the CPU)

== GPU memory per GPU: states / left for activations (80 GB, 4 GB reserved)
x8 FP32 grads, expert opt 100% GPU:  76.4 /  -0.4
x8 FP32 grads, expert opt 30% GPU :  53.3 /  22.7
x8 FP32 grads, expert opt on CPU  :  43.4 /  32.6
x8 BF16 grads, expert opt on CPU  :  30.2 /  45.8
x8 BF16 grads, all opt on CPU     :  26.5 /  49.5
x4 FP32 grads, expert opt 100% GPU: 138.0 / -62.0
x4 FP32 grads, expert opt 30% GPU :  91.7 / -15.7
x4 FP32 grads, expert opt on CPU  :  71.9 /   4.1
x4 BF16 grads, expert opt on CPU  :  50.4 /  25.6
x4 BF16 grads, all opt on CPU     :  43.0 /  33.0

== host RAM (GB): steady / while loading a checkpoint
x8 (RAM 2048) expert opt 70% on CPU: 769 / 851
x8 (RAM 2048) expert opt 100% on CPU: 928 / 1010
x4 (RAM 1024) expert opt 70% on CPU: 769 / 851
x4 (RAM 1024) expert opt 100% on CPU: 928 / 1010
```

## Reading
- x8: host tables with the planned slices reach ~2.9-3.2 s exposed per step (13-25%), of which ~2.3-2.5 s
  is the expert optimizer share on the CPU (update + PCIe). At the same HBM left as PR #2 (17 GB), slice 1
  as committed is slower than PR #2 (6.2-6.6 s vs 5.3-5.8 s); from the fused-passes slice on it is faster
  (4.6-5.0 s, then 3.8-4.2 s with background accumulation, 2.4-2.6 s with the deferred update).
- x4: PR #2 does not fit at all; host tables fit only with the whole expert optimizer on the CPU and leave
  4 GB/GPU with FP32 gradients (BF16 backbone gradients would leave ~26 GB: a numerics experiment). Host
  RAM is then 928 GB steady and 1010 GB while loading, against 1 TB for half a node: too tight with the OS
  and page cache; x4 needs the whole node's RAM or a smaller expert offload.
- Order: fused touched-row passes; HBM levers that cut the expert offload share; background accumulation;
  deferred update. Calibrate first: run_on_h100.sh measures concurrent bandwidth, AdamW at the production
  thread counts, the subnormal penalty, and the host path at x8 and x4.

## Placement
| component | x8 | x4 |
|---|---|---|
| Engram table, FP32 grad, Adam state | RAM; update on CPU | RAM; update on CPU |
| Engram dense part (proj, conv, norms) | GPU | GPU |
| row gather / duplicate sum / accumulate | CPU / GPU / CPU | CPU / GPU / CPU |
| expert weights + grads | GPU | GPU |
| expert optimizer | ~53-70% on CPU | all on CPU |
| dense optimizer | GPU | GPU or CPU |
