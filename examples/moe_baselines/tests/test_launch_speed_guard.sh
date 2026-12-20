#!/bin/bash
# F4 fix 1: stepped·Lory 프리셋은 speed off 만 허용 — 다른 MOE_SPEED 는 --dry-run(srun·--local·--submit 경로)에서도 [ERROR]·rc 1, off 는 통과.
#   bash examples/moe_baselines/tests/test_launch_speed_guard.sh      (컨테이너·GPU 불필요)
set -u
L=$(cd "$(dirname "$0")/.." && pwd)/launch.sh
D=$(mktemp -d); trap 'rm -rf "$D"' EXIT
export RUNS_ROOT=$D SIM_DATA_LIST=${SIM_DATA_LIST:-/groups/AI-LMM/users/taehwak.kwon/exp/fwe-simbatch/full/out/sim.tsv}
fail=0
for p in stepped lory_warmup lory; do
  for m in a2a a2a_nocg full graph; do
    for extra in "" "--smoke 25 --local" "--submit"; do
      # shellcheck disable=SC2086
      out=$(MOE_SPEED=$m bash "$L" $p $extra --dry-run 2>&1); rc=$?
      if [ $rc = 1 ] && grep -q "^\[ERROR\] MOE_SPEED/PRESET_SPEED=$m: --moe-\(stepped\|lory\) 프리셋($p)은 off 만 허용" <<< "$out" \
         && ! grep -q "^ run \|^sbatch " <<< "$out"; then echo "ok   $p MOE_SPEED=$m ${extra:-(srun)} rejected"
      else echo "FAIL $p MOE_SPEED=$m ${extra:-(srun)} rc=$rc: $(grep ERROR <<< "$out" | head -1)"; fail=1; fi
    done
  done
  for m in off ""; do
    out=$(MOE_SPEED=$m bash "$L" $p --dry-run 2>&1); rc=$?
    if [ $rc = 0 ] && grep -q "^ speed    : off" <<< "$out"; then echo "ok   $p MOE_SPEED=${m:-<unset>} accepted"
    else echo "FAIL $p MOE_SPEED=${m:-<unset>} rc=$rc"; fail=1; fi
  done
done
# 다른 프리셋은 그대로: token full, hidden_avg a2a, ours_1x23 a2a_nocg 가 통과.
for pm in token:full hidden_avg:a2a ours_1x23:a2a_nocg; do
  p=${pm%%:*}; m=${pm#*:}
  out=$(MOE_SPEED=$m bash "$L" $p --dry-run 2>&1); rc=$?
  if [ $rc = 0 ] && grep -q "^ speed    : $m " <<< "$out"; then echo "ok   $p MOE_SPEED=$m accepted"
  else echo "FAIL $p MOE_SPEED=$m rc=$rc"; fail=1; fi
done
[ $fail = 0 ] && echo "ALL PASS" || { echo "SOME FAILED"; exit 1; }
