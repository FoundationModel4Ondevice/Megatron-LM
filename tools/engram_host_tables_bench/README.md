# Engram host tables: H100 test and benchmark kit

Branch `engram/host-tables-bench` = PR #3 (`engram/host-tables`) + this folder. Not for merging.

```bash
git fetch https://github.com/FoundationModel4Ondevice/Megatron-LM engram/host-tables-bench
git checkout FETCH_HEAD          # or: git switch -c engram/host-tables-bench FETCH_HEAD
bash tools/engram_host_tables_bench/run_on_h100.sh      # whole node, unattended, 40-60 min
# SLURM: edit run_on_h100.slurm, then  mkdir -p logs && sbatch tools/engram_host_tables_bench/run_on_h100.slurm
```

Needs 4 or 8 GPUs, `torch` and `pytest` importable by `$PY` (default `python3`; set
`PY="uv run python"` for a uv environment), and the node to itself (the CPU benchmarks share the
memory bandwidth). It writes `results/<host>_<time>/` and `results/<host>_<time>.tgz`.

Send back `results/<host>_<time>/summary.md` (short, paste-friendly) or the `.tgz`. If this
checkout can push: `git add tools/engram_host_tables_bench/results/<host>_<time> && git commit -m
"H100 results" && git push <fork remote> HEAD:engram/host-tables-bench`.

What it runs: the host-table unit tests at 8 and 4 GPUs (EP over all ranks), concurrent CPU
benchmarks per GPU bound to its NUMA node (bandwidth, AdamW, subnormal AdamW), and the host-path
benchmark (row gather, backward accumulation, per-step passes). `REPORT.md` and `sim_dgx.py` hold
the simulation these numbers will replace.
