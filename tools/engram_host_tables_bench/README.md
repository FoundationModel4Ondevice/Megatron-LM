# Engram host tables: H100 test and benchmark kit

Branch `engram/host-tables-bench` = PR #3 (`engram/host-tables`) + this folder. Not for merging.
It runs unattended on one cloud H100 instance (4 or 8 GPUs) after a `git clone` or `git pull`.

## On a cloud H100 instance

```bash
# 1) code
git clone -b engram/host-tables-bench https://github.com/FoundationModel4Ondevice/Megatron-LM
cd Megatron-LM                                  # later runs: git pull
# 2) environment: an NGC PyTorch image (docker/.ngc_version.dev, e.g. nvcr.io/nvidia/pytorch:26.11-py3)
#    already has torch; add the few test dependencies:
python3 -m pip install -r tools/engram_host_tables_bench/requirements.txt
# 3) run (1.5-2 h, keep the instance otherwise idle: the CPU benchmarks share memory bandwidth)
PUSH_RESULTS=1 bash tools/engram_host_tables_bench/run_on_h100.sh
```

- `PUSH_RESULTS=1` commits `results/<host>_<time>/` and pushes it to `origin`
  `engram/host-tables-bench` (needs push access; set `PUSH_REMOTE` / `PUSH_BRANCH` to change).
  Without push access, send back `results/<host>_<time>/summary.md` (short) or the `.tgz`.
- Another Python: `PY="uv run python" bash ...`. Inside a container without `numactl` or without
  `CAP_SYS_NICE`, the kit still runs; `status.txt` records that memory was not NUMA-bound.
- SLURM instead of a plain instance: edit `run_on_h100.slurm`, then
  `mkdir -p logs && sbatch tools/engram_host_tables_bench/run_on_h100.slurm`.

## What it runs

The host-table unit tests at 8 and 4 GPUs (EP over all ranks); concurrent CPU benchmarks, one per
GPU bound to its NUMA node (bandwidth, AdamW, subnormal AdamW); the host-path benchmark (row
gather, backward accumulation, per-step passes); the overlap benchmark (does the table AdamW hide
behind the next step, and how much does it slow the GPU: Gate G1 of the overlap plan, verdict in
`summary.md`); and, at x4 and full size, the host memory peak through a step, a checkpoint save and
a load (needs about 460 GiB free RAM and 290 GiB free disk in `MEMCKPT_DIR`, default
`$TMPDIR` or `/tmp`; it skips with a message otherwise). `REPORT.md` and `sim_dgx.py` hold the simulation
these numbers will replace. Each job's exit code is in `status.txt`; `summary.md` condenses all.
