#!/bin/bash
# Routing trace + expert-cache simulation of a finished moe_baselines run (inside the container, ONE GPU).
# Protocol and outputs: research/eval/MEASUREMENT.md.
#
#   run_routetrace.sh <run> [extra bench args...]
#     <run> : run name under RUNS_ROOT (dense | token_qb | ...)
#   env: GPU_LIST (CUDA_VISIBLE_DEVICES, one GPU), CKPT_STEP (default latest), MASTER_PORT,
#        OUT (default research/eval/results/<run>/routetrace), REF (default research/eval/results/<run>/pg19.json),
#        PG19_MANIFEST, WINDOWS (traced rows, default 128), LES_K (LES prediction width, default 8; token routers only),
#        FULL_NLL (1 = score every PG19 row and compare the loss with REF, default 1; a missing REF is a failure
#        unless ALLOW_NO_REF=1),
#        SIM (1 = run cache_sim.py after the trace, default 1), SIM_ARGS, PARAM_KEY (expected_params.json key to
#        cross-check the parameter count, e.g. token | stepped | ours_6x18).
#   The MODELED decode-latency sweep (les_latency.py) is NOT run here: it is CPU-only and would hold the GPU
#   allocation. Run it afterwards as a separate CPU step (command printed at the end; --windows 32, both
#   I/O regimes: overlap and bandwidth-bound).
#   cache_sim emits the LES rows for both upstream semantics (FK tc-mb@410b7f1, pure OM OpenBMB@a64932e),
#   c >= top-k only, plus the OM window-off rows and the no-cache baseline (cache_sim.py docstring).
#   e.g. GPUS=1 research/runs/tools/gtest.sh env GPU_LIST=0 \
#          bash examples/moe_baselines/bench/run_routetrace.sh token_qb
# Runs at EP 1 with world 1 (bench_eval asserts it); eval_args.py already drops CUDA graphs.
set -euo pipefail
HERE=$(cd "$(dirname "$(readlink -f "$0")")" && pwd)
RUN=${1:?run}; shift
EVAL_ROOT=${EVAL_ROOT:-/groups/AI-LMM/users/taehwak.kwon/research/eval}
PG19_MANIFEST=${PG19_MANIFEST:-$EVAL_ROOT/data/pg19/llama32/manifest.json}
OUT=${OUT:-$EVAL_ROOT/results/$RUN/routetrace}
REF=${REF:-$EVAL_ROOT/results/$RUN/pg19.json}
mkdir -p "$OUT"
echo "[run_routetrace] $RUN out=$OUT ref=$REF windows=${WINDOWS:-128} les_k=${LES_K:-8} full_nll=${FULL_NLL:-1}"
# run_bench.sh writes eval_args.txt / load_info.json into OUT (a subdirectory: the bench run's files stay).
NPROC=1 EP=1 OUT=$OUT EVAL_ROOT=$EVAL_ROOT bash "$HERE/run_bench.sh" "$RUN" routetrace \
  --bench-pg19-manifest "$PG19_MANIFEST" --bench-trace-ref "$REF" \
  --bench-trace-windows "${WINDOWS:-128}" --bench-les-k "${LES_K:-8}" --bench-trace-full-nll "${FULL_NLL:-1}" \
  --bench-trace-allow-no-ref "${ALLOW_NO_REF:-0}" "$@"

TRACE=$OUT/routing/pg19.npz
XP=()
[ -n "${PARAM_KEY:-}" ] && XP=(--expected-params "$HERE/../expected_params.json" --param-key "$PARAM_KEY")
if [ "${SIM:-1}" = 1 ] && python3 -c 'import numba' 2>/dev/null; then
  for RESET in window bos; do
    python3 "$HERE/cache_sim.py" "$TRACE" --reset "$RESET" "${XP[@]}" ${SIM_ARGS:-}
  done
else
  # without numba the simulator is plain Python (slow): do not hold the GPU allocation for it
  echo "[run_routetrace] cache_sim skipped (SIM=${SIM:-1}, numba importable: $(python3 -c 'import numba' 2>/dev/null && echo yes || echo no))."
  echo "  run on CPU (numpy + numba): for r in window bos; do python3 $HERE/cache_sim.py $TRACE --reset \$r ${XP[*]} ${SIM_ARGS:-}; done"
fi
echo "[run_routetrace] done: $OUT/routetrace_pg19.json $OUT/routing/pg19.npz $OUT/routing/pg19.sim_{window,bos}.json"
echo "  modeled latency (CPU step, numpy + numba, not in this GPU job):"
echo "  python3 $HERE/les_latency.py $TRACE --out $OUT/routing/pg19.latency_modeled.json --windows 32 --threads 48"
