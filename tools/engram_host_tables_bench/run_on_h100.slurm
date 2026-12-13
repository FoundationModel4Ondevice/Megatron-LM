#!/bin/bash
# One whole DGX H100 node for the Engram host-table tests and benchmarks (about 40-60 min).
# Edit the account and partition, then from the checkout root:
#   mkdir -p logs && sbatch tools/engram_host_tables_bench/run_on_h100.slurm
#SBATCH --job-name=engram-host-bench
#SBATCH --account=<SLURM_ACCOUNT>
#SBATCH --partition=<SLURM_PARTITION>
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=8
#SBATCH --exclusive
#SBATCH --time=02:00:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err
set -u
cd "${SLURM_SUBMIT_DIR:?submit from the checkout root}"
# Uncomment for a uv-managed environment (run `uv sync --extra training --extra dev` once first):
# export PY="uv run python"
bash tools/engram_host_tables_bench/run_on_h100.sh
