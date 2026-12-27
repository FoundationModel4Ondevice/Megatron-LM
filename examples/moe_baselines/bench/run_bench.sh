#!/bin/bash
# Offline benchmark evaluation of a finished moe_baselines run (inside the container, one node).
#
#   run_bench.sh <run> <modes> [extra bench args...]
#     <run>   : run name under RUNS_ROOT (dense | token_qb | ...)
#     <modes> : comma list of paloma,pg19,selftest,lmeval (bench_eval.py)
#   env: NPROC (GPUs, default 1), EP (expert parallel, default 1; lm-eval is validated at EP 1 only — see scorer.py), GPU_LIST (CUDA_VISIBLE_DEVICES),
#        CKPT_STEP (default latest), OUT (default research/eval/results/<run>), MASTER_PORT.
#   e.g. GPUS=8 research/runs/tools/gtest.sh env NPROC=4 GPU_LIST=0,1,2,3 \
#          bash examples/moe_baselines/bench/run_bench.sh token_qb paloma
set -euo pipefail
HERE=$(cd "$(dirname "$(readlink -f "$0")")" && pwd)
REPO=$(cd "$HERE/../../.." && pwd)
RUN=${1:?run}; MODES=${2:?modes}; shift 2
RUNS_ROOT=${RUNS_ROOT:-/groups/AI-LMM/users/taehwak.kwon/research/runs}
EVAL_ROOT=${EVAL_ROOT:-/groups/AI-LMM/users/taehwak.kwon/research/eval}
NPROC=${NPROC:-1}; EP=${EP:-1}
OUT=${OUT:-$EVAL_ROOT/results/$RUN}
mkdir -p "$OUT"
[ -n "${GPU_LIST:-}" ] && export CUDA_VISIBLE_DEVICES=$GPU_LIST
mapfile -t MARGS < <(python3 "$HERE/eval_args.py" "$RUNS_ROOT/$RUN" --ep "$EP" --world "$NPROC" ${CKPT_STEP:+--ckpt-step $CKPT_STEP})
export PYTHONPATH=$REPO:$EVAL_ROOT/pylibs:/groups/AI-LMM/users/taehwak.kwon/research/runs/pylibs
export HF_HOME=$EVAL_ROOT/hf_cache HF_DATASETS_OFFLINE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1
export CUDA_DEVICE_MAX_CONNECTIONS=1
export PYTORCH_CUDA_ALLOC_CONF=${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}
echo "[run_bench] $RUN modes=$MODES nproc=$NPROC ep=$EP out=$OUT commit=$(git -C "$REPO" rev-parse --short HEAD)$(git -C "$REPO" diff --quiet || echo -dirty)"
printf '%s\n' "${MARGS[@]}" > "$OUT/eval_args.txt"
cd "$REPO"
exec torchrun --nproc-per-node "$NPROC" --master-port "${MASTER_PORT:-29611}" \
  "$HERE/bench_eval.py" "${MARGS[@]}" --bench-modes "$MODES" --bench-out "$OUT" "$@"
