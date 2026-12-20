#!/bin/bash
# runs/lory.sbatch 의 단계 판단(warmup -> upcycle -> lory)이 어디서 끊겨도 이어지는지: 가짜 launch.sh·upcycle·srun 으로 확인.
#   bash examples/moe_baselines/tests/test_lory_pipeline.sh      (컨테이너·GPU 불필요)
set -u
D=$(mktemp -d); trap 'rm -rf "$D"' EXIT
SB=$(cd "$(dirname "$0")/.." && pwd)/runs/lory.sbatch
mkdir -p "$D/fake/tools" "$D/bin" "$D/runs"
CALLS=$D/calls
# 가짜 런처: 프리셋 이름과 시작 iteration 을 기록. warmup 은 FAIL_WARMUP=1 이면 2000 에서 저장하고 실패.
cat > "$D/fake/launch.sh" <<'EOS'
#!/bin/bash
ck=$RUNS_ROOT/$RUN_NAME/checkpoints; mkdir -p "$ck"
t=$(cat "$ck/latest_checkpointed_iteration.txt" 2>/dev/null || echo 0)
echo "$1:$RUN_NAME:from$t" >> "$CALLS"
if [ "$1" = lory_warmup ]; then
  if [ "${FAIL_WARMUP:-0}" = 1 ]; then echo 2000 > "$ck/latest_checkpointed_iteration.txt"; exit 1; fi
  echo "$LORY_WARMUP_ITERS" > "$ck/latest_checkpointed_iteration.txt"
  mkdir -p "$ck/$(printf 'iter_%07d' "$LORY_WARMUP_ITERS")"
fi
exit 0
EOS
# 가짜 upcycle: FAIL_UPCYCLE=1 이면 트래커 없이 실패(중간에 끊긴 경우).
cat > "$D/fake/tools/lory_upcycle.py" <<'EOS'
import os, sys
a = dict(zip(sys.argv[1::2], sys.argv[2::2]))
open(os.environ['CALLS'], 'a').write(f"upcycle:{open(a['--src'] + '/latest_checkpointed_iteration.txt').read().strip()}\n")
if os.environ.get('FAIL_UPCYCLE') == '1':
    sys.exit(1)
os.makedirs(a['--dst'], exist_ok=True)
open(a['--dst'] + '/latest_checkpointed_iteration.txt', 'w').write(a['--expect-iteration'])
EOS
# srun 흉내: 'env' 부터 실행(컨테이너 단계), ensure_sqsh 같은 나머지는 무시. scontrol: node-2 아님.
printf '#!/bin/bash\nwhile [ $# -gt 0 ] && [ "$1" != env ]; do shift; done\n[ $# -gt 0 ] && exec "$@"\nexit 0\n' > "$D/bin/srun"
printf '#!/bin/bash\necho gpu-dit-queue-st-p5-node-8\n' > "$D/bin/scontrol"
printf '#!/bin/bash\nexec python3 "$@"\n' > "$D/bin/python"
chmod +x "$D"/bin/* "$D/fake/launch.sh"
export PATH=$D/bin:$PATH LORY_SBATCH_TEST_DIR=$D/fake RUNS_ROOT=$D/runs CALLS SLURM_JOB_ID=1 SLURM_JOB_NODELIST=x
fail=0
run() { : > "$CALLS"; env "$@" bash "$SB" > "$D/out" 2>&1; echo $?; }
expect() {  # expect <name> <rc> <calls...>
  local name=$1 rc=$2; shift 2
  local got; got=$(tr '\n' ' ' < "$CALLS" | sed 's/ $//')
  if [ "$RC" = "$rc" ] && [ "$got" = "$*" ]; then echo "PASS $name"
  else echo "FAIL $name: rc $RC (want $rc), calls [$got] (want [$*])"; cat "$D/out"; fail=1; fi
}
W=lory_warmup:lory_warmup; L=lory:lory
RC=$(run FAIL_WARMUP=1);  expect "warmup interrupted"        1 "$W:from0"
RC=$(run);                expect "resume warmup -> all"      0 "$W:from2000 upcycle:2384 $L:from2384"
RC=$(run);                expect "rerun: lory only"          0 "$L:from2384"
rm -rf "$D/runs"
RC=$(run FAIL_UPCYCLE=1); expect "upcycle interrupted"       1 "$W:from0 upcycle:2384"
RC=$(run);                expect "rerun: upcycle -> lory"    0 "upcycle:2384 $L:from2384"
rm -rf "$D/runs"; mkdir -p "$D/runs/lory_warmup/checkpoints"; echo 2400 > "$D/runs/lory_warmup/checkpoints/latest_checkpointed_iteration.txt"
RC=$(run);                expect "warmup overshoot refused"  1 ""
rm -rf "$D/runs"
RC=$(run MOE_SPEED=a2a);  expect "speed other than off refused" 1 ""
RC=$(run MOE_SPEED=off);  expect "speed off accepted"        0 "$W:from0 upcycle:2384 $L:from2384"
rm -rf "$D/runs"; mkdir -p "$D/runs/lory_warmup/checkpoints"; echo 2384 > "$D/runs/lory_warmup/checkpoints/latest_checkpointed_iteration.txt"
RC=$(run);                expect "warmup iter dir not local: refused" 1 ""
grep -q "iter_0002384 가 로컬에 없다" "$D/out" || { echo "FAIL missing-iter message"; cat "$D/out"; fail=1; }
rm -rf "$D/runs"
RC=$(run LORY_WARMUP_ITERS=50 RUN_NAME=s WARM_RUN_NAME=sw); expect "names / iters" 0 "lory_warmup:sw:from0 upcycle:50 lory:s:from50"
[ "$fail" = 0 ] && echo ALL PASS || exit 1
