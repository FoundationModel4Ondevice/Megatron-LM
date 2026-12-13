#!/bin/bash
# Run on one H100 node (DGX H100), unattended:
#   1) the Engram host-table unit tests at 8 and 4 GPUs (EP over all ranks);
#   2) concurrent CPU benchmarks (bandwidth, dense AdamW, subnormal AdamW), one process per GPU,
#      each on disjoint cores of its GPU's NUMA node, all phases started at the same time;
#   3) concurrent host-path benchmarks (row gather, backward accumulation, per-step passes).
# Thread counts: production default after --bind-to-gpu-numa-node is (logical CPUs of the
# socket) / (local ranks): 14 at x8 and 28 at x4 on a DGX H100; 1 is torchrun's default.
#
# usage (from a checkout of branch engram/host-tables-bench):
#   bash tools/engram_host_tables_bench/run_on_h100.sh            # this checkout
#   PY="uv run python" bash tools/engram_host_tables_bench/run_on_h100.sh
#   bash tools/engram_host_tables_bench/run_on_h100.sh OTHER_CHECKOUT
#   PUSH_RESULTS=1 bash tools/engram_host_tables_bench/run_on_h100.sh   # commit + push results
# Under SLURM: sbatch tools/engram_host_tables_bench/run_on_h100.slurm (edit account/partition).
# Results: tools/engram_host_tables_bench/results/<host>_<time>/ plus <same>.tgz;
# summary.md there is short enough to paste back; status.txt lists every job's exit code.
# Note: the unit-test conftest tries to download test data to /opt/data if it is missing; a
# failed download only prints a warning.
set -u
export CUDA_DEVICE_ORDER=PCI_BUS_ID
PY=${PY:-python3}
SIM=$(cd "$(dirname "$0")" && pwd)
REPO=$(cd "${1:-$SIM/../..}" && pwd) || exit 1
OUT=$SIM/results/$(hostname -s)_$(date +%m%d_%H%M)
mkdir -p "$OUT"
STATUS=$OUT/status.txt
: > "$STATUS"
trap 'jobs -p | xargs -r kill 2>/dev/null' EXIT INT TERM
log() { echo "$*" | tee -a "$STATUS"; }

# --- preflight -------------------------------------------------------------------------
if ! (cd "$REPO" && $PY -c "import torch, pytest, megatron.core.models.engram.host_table") \
    > "$OUT/preflight.log" 2>&1; then
  log "FATAL: $PY cannot import torch and megatron.core from $REPO (see preflight.log)"
  exit 1
fi
NGPU=$($PY -c "import torch; print(torch.cuda.device_count())")
log "python: $PY, GPUs: $NGPU"
[ "$NGPU" -ge 4 ] || { log "FATAL: need at least 4 GPUs"; exit 1; }
MEMBIND=0
if ! command -v numactl > /dev/null; then
  log "WARN: numactl missing; CPUs bound with taskset, memory NOT bound"
elif numactl --membind=0 true 2> /dev/null; then
  MEMBIND=1
else
  log "WARN: numactl --membind not permitted (container without CAP_SYS_NICE?); memory NOT bound"
fi

{
  date; uptime
  $PY -c "import torch; print(torch.__version__, torch.version.cuda); print(torch.__config__.parallel_info())"
  nvidia-smi; nvidia-smi topo -m; lscpu; numactl -H; free -g; swapon --show
  echo "THP: $(cat /sys/kernel/mm/transparent_hugepage/enabled) defrag: $(cat /sys/kernel/mm/transparent_hugepage/defrag)"
  echo "numa_balancing: $(cat /proc/sys/kernel/numa_balancing)"
  echo "cgroup memory.max: $(cat /sys/fs/cgroup/memory.max 2>/dev/null)"
  echo "cgroup cpuset: $(cat /sys/fs/cgroup/cpuset.cpus.effective 2>/dev/null)"
  env | grep -E '^(OMP|MKL|CUDA|NCCL)_'
  cd "$REPO" && git log --oneline -1 && git status --short
} > "$OUT/env.txt" 2>&1

# --- GPU -> NUMA node and disjoint CPU slots --------------------------------------------
declare -A NODE
for ((g = 0; g < NGPU; g++)); do
  bus=$(nvidia-smi --query-gpu=pci.bus_id --format=csv,noheader -i $g | tr 'A-F' 'a-f')
  NODE[$g]=$(cat "/sys/bus/pci/devices/${bus: -12}/numa_node" 2>/dev/null || echo -1)
  log "GPU $g -> NUMA node ${NODE[$g]}"
done

# bind_prefix GPU RANKS: binding for GPU's process when GPUs 0..RANKS-1 run at once. Each process
# gets a disjoint share of its node's cores (with siblings); the thread count is set separately.
bind_prefix() {
  local gpu=$1 ranks=$2 node=${NODE[$1]} slot=0 slots=0 g cpus
  if [ "$node" -lt 0 ]; then log "WARN: GPU $gpu has no NUMA node; unbound" >&2; return; fi
  for ((g = 0; g < ranks; g++)); do
    if [ "${NODE[$g]}" = "$node" ]; then
      [ $g -lt $gpu ] && slot=$((slot + 1))
      slots=$((slots + 1))
    fi
  done
  cpus=$($PY "$SIM/cpu_slots.py" "$node" $slot $slots) || { log "WARN: no CPU slot for GPU $gpu" >&2; return; }
  if [ $MEMBIND = 1 ]; then
    echo "numactl --physcpubind=$cpus --membind=$node"
  elif command -v numactl > /dev/null; then
    echo "numactl --physcpubind=$cpus"
  else
    echo "taskset -c $cpus"
  fi
}

# run_round TAG RANKS THREADS SCRIPT ARGS...: one process per GPU 0..RANKS-1, same start time.
run_round() {
  local tag=$1 ranks=$2 threads=$3 script=$4
  shift 4
  local start=$(($(date +%s) + ${LEAD:-90})) pids=() g prefix
  for ((g = 0; g < ranks; g++)); do
    prefix=$(bind_prefix $g $ranks)
    echo "$prefix" > "$OUT/$tag.r$g.bind"
    CUDA_VISIBLE_DEVICES=$g OMP_NUM_THREADS=$threads PYTHONPATH=$REPO \
      timeout -k 10 ${RUN_TIMEOUT:-1200} $prefix $PY "$SIM/$script" --threads $threads --start-at $start "$@" \
      > "$OUT/$tag.r$g.json" 2> "$OUT/$tag.r$g.err" &
    pids+=($!)
  done
  for g in "${!pids[@]}"; do
    wait "${pids[$g]}"
    log "$tag rank $g exit $?"
  done
}

# --- 1) unit tests ---------------------------------------------------------------------
T="tests/unit_tests/models/engram/test_host_tables.py tests/unit_tests/models/engram/test_host_tables_ddp.py tests/unit_tests/models/engram/test_host_tables_training.py tests/unit_tests/models/engram/test_host_tables_checkpoint.py"
for n in 8 4; do
  [ "$NGPU" -ge $n ] || continue
  (cd "$REPO" && CUDA_VISIBLE_DEVICES=$(seq -s, 0 $((n - 1))) timeout -k 30 1800 \
    $PY -m torch.distributed.run --standalone --nproc-per-node $n --log-dir "$OUT/unit_np$n" --tee 3 \
    -m pytest -x -q -p no:cacheprovider $T) > "$OUT/unit_np$n.log" 2>&1
  rc=$?
  log "unit np$n exit $rc: $(grep -hE '[0-9]+ (passed|failed)' "$OUT/unit_np$n.log" | sort | uniq -c | tr '\n' ' ')"
done

# --- 2) CPU benchmarks: x8 at 14 and 1 thread, x4 (GPUs 0-3) at 28 and 14 threads --------
for config in "8 14" "8 1" "4 28" "4 14"; do
  set -- $config
  [ "$NGPU" -ge $1 ] && run_round "cpu_x$1_t$2" $1 $2 bench_cpu.py
done

# --- 3) host path: x8 (1.25M rows/table) and x4 (2.5M rows/table, 64 micro-batches) -------
for config in "8 14 1250000 32" "8 1 1250000 32" "4 28 2500000 64"; do
  set -- $config
  [ "$NGPU" -ge $1 ] || continue
  for dist in uniform zipf; do
    run_round "host_x$1_t$2_$dist" $1 $2 bench_host_path.py --rows $3 --micro $4 --dist $dist
  done
done

# --- 4) overlap: does the table AdamW hide behind the next step, and does it slow the GPU? ---
# Gate G1 of the overlap plan reads these (summary.md prints the verdict).
[ "$NGPU" -ge 8 ] && LEAD=240 RUN_TIMEOUT=1800 run_round overlap_x8_t14 8 14 bench_overlap.py \
  --rows 1250000 --ranks 8 --micro 32
LEAD=300 RUN_TIMEOUT=3000 run_round overlap_x4_t28 4 28 bench_overlap.py --rows 2500000 --ranks 4 --micro 64

# --- 5) x4 host memory through a step, a checkpoint save and a load (full size) ----------
MEMCKPT_DIR=${MEMCKPT_DIR:-${TMPDIR:-/tmp}/engram_host_memory_ckpt}
(cd "$REPO" && CUDA_VISIBLE_DEVICES=0,1,2,3 PYTHONPATH=$REPO timeout -k 30 3600 \
  $PY -m torch.distributed.run --standalone --nproc-per-node 4 \
  "$SIM/bench_host_memory.py" --ckpt-dir "$MEMCKPT_DIR") > "$OUT/host_memory_x4.log" 2>&1
log "host_memory_x4 exit $?"

failed=$(grep -c "exit [1-9]" "$STATUS")
log "done: $failed failed job(s); results in $OUT"
$PY "$SIM/summarize.py" "$OUT" > "$OUT/summary.md" 2> "$OUT/summarize.err" || log "WARN: summarize failed"
tar -czf "$OUT.tgz" -C "$(dirname "$OUT")" "$(basename "$OUT")"
echo "summary: $OUT/summary.md   archive: $OUT.tgz"
if [ "${PUSH_RESULTS:-0}" = 1 ]; then
  # Send the results folder back through git (a cloud instance with push access to the fork).
  (cd "$REPO" && git add -f "$OUT" \
    && git -c user.name="${GIT_AUTHOR_NAME:-engram-host-bench}" \
           -c user.email="${GIT_AUTHOR_EMAIL:-engram-host-bench@localhost}" \
           commit -q -m "H100 results $(basename "$OUT")" \
    && git push -q "${PUSH_REMOTE:-origin}" HEAD:"${PUSH_BRANCH:-engram/host-tables-bench}") \
    && echo "pushed results to ${PUSH_REMOTE:-origin} ${PUSH_BRANCH:-engram/host-tables-bench}" \
    || echo "WARN: pushing the results failed; send summary.md or the .tgz instead"
fi
[ "$failed" -eq 0 ]
