#!/bin/bash
# launch.sh 꼬리(학습 실행 이후)를 떼어 가짜 학습기·가짜 이관 도구로 돌린다:
#   (1) 이관이 항상 실패해도 종료코드 == 학습 rc,  (2) 학습이 끝날 때 이관 pass 가 도는 중(30초 sleep)이어도 루프를 죽이고
#   마지막 pass 를 한 번 더 돌린 뒤 바로 끝남,  (3) 루프·자식(sleep·python) 프로세스가 남지 않음,  (4) smoke 는 기본으로 이관 안 함,
#   (5) 마지막 pass 는 --max-seconds 를 받고, 도구가 그걸 무시해도 OFFLOAD_FINAL_TIMEOUT + GRACE 뒤 잘림,
#   (6) 느린 마지막 pass 중 TERM 이 와도 종료코드 == 학습 rc.
set -u
D=$(mktemp -d); trap 'rm -rf "$D"' EXIT
SRC=$(cd "$(dirname "$0")/.." && pwd)/launch.sh
mkdir -p "$D/tools" "$D/ck"
echo 'import sys; sys.exit(0)' > "$D/tools/check_params.py"
# 가짜 이관. FAKE_MODE=loopslow: 첫 호출(루프)은 30초 pass, 그 뒤는 기록 후 rc 1.
#   final_obey: 마지막 pass(--max-seconds 있음)가 그 시간만큼만 잔다.  final_ignore: 마지막 pass 가 30초 잔다(마감 무시).
cat > "$D/tools/ckpt_offload.py" <<PY
import os, sys, time
d, mode = "$D", os.environ.get("FAKE_MODE", "loopslow")
open(d + "/calls", "a").write(" ".join(sys.argv[1:]) + "\n")
final = "--max-seconds" in sys.argv
if mode == "loopslow" and not os.path.exists(d + "/slept"):
    open(d + "/slept", "w").close(); time.sleep(30)
elif final and mode == "final_obey":
    time.sleep(min(30, float(sys.argv[sys.argv.index("--max-seconds") + 1])))
elif final and mode == "final_ignore":
    time.sleep(30)
sys.exit(1)
PY
mk_tail() {  # $1 = SMOKE
  { echo 'set -euo pipefail'; echo "HERE=$D SMOKE=$1 CKPT_DIR=$D/ck LOG=$D/log PARAM_KEY=x PARAM_WAIT=1 RUN_NAME=r"
    echo 'CMD=(bash -c "sleep \$FAKE_SLEEP; exit \$FAKE_RC")'; echo 'export FAKE_RC FAKE_SLEEP'
    sed -n '/^"\${CMD\[@\]}" > >(tee/,$p' "$SRC"; } > "$D/tail$1.sh"
}
mk_tail 0; mk_tail 5
fail=0
run() {  # run <label> <expect_rc> <max_s> [term_after_s] ; env passes through
  rm -f "$D/calls" "$D/slept"
  local t0 got dt n
  t0=$(date +%s)
  if [ -n "${4:-}" ]; then
    bash "$D/tail0.sh" >"$D/out" 2>&1 & local P=$!
    sleep "$4"; kill -TERM "$P"; wait "$P"; got=$?
  else
    bash "$D/tail0.sh" >"$D/out" 2>&1; got=$?
  fi
  dt=$(( $(date +%s) - t0 ))
  n=$(wc -l < "$D/calls" 2>/dev/null || echo 0)
  echo "$1: exit=$got (want $2), ${dt}s (max $3), offload calls=$n, last: $(tail -1 "$D/calls" 2>/dev/null)"
  [ "$got" = "$2" ] || fail=1
  [ "$dt" -le "$3" ] || { echo "  너무 오래 걸림"; fail=1; }
  [ "$n" -ge 2 ] || { echo "  마지막 pass 가 안 돌았다"; fail=1; }
  grep -q "$D/ck s3://b/_test/r" "$D/calls" || { echo "  이관 인자 틀림"; fail=1; }
  tail -1 "$D/calls" | grep -q -- "--max-seconds" || { echo "  마지막 pass 에 --max-seconds 없음"; fail=1; }
}
export OFFLOAD_EVERY=1 OFFLOAD_S3_ROOT=s3://b/_test FAKE_SLEEP=3
for rc in 0 7; do FAKE_RC=$rc FAKE_MODE=loopslow run "loop pass in flight, rc=$rc" $rc 15; done
FAKE_RC=7 FAKE_MODE=final_obey OFFLOAD_FINAL_TIMEOUT=4 run "final pass obeys deadline 4s" 7 15
FAKE_RC=7 FAKE_MODE=final_ignore OFFLOAD_FINAL_TIMEOUT=2 OFFLOAD_FINAL_GRACE=2 run "final pass ignores deadline, cut at 2+2s" 7 15
FAKE_RC=7 FAKE_MODE=final_ignore run "TERM during slow final pass" 7 15 7
grep -q "마지막 이관 중 신호" "$D/out" || { echo "  trap 메시지 없음"; fail=1; }
sleep 1
[ -z "$(pgrep -f "$D/" || true)$(pgrep -fx "sleep 1920" || true)" ] || { echo "이관 루프/자식 프로세스 남음:"; pgrep -af "$D/"; fail=1; }
rm -f "$D/calls"
FAKE_RC=0 FAKE_SLEEP=0 SMOKE_CKPT=1 bash "$D/tail5.sh" >"$D/out" 2>&1
[ ! -s "$D/calls" ] || { echo "smoke 가 기본으로 이관했다"; fail=1; }
[ "$fail" = 0 ] && echo PASS || { echo FAIL; cat "$D/out"; exit 1; }
