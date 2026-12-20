#!/bin/bash
# launch.sh 꼬리(학습 실행 이후)를 떼어 가짜 학습기·가짜 이관 도구로 돌린다:
#   (1) 이관이 항상 실패해도 종료코드 == 학습 rc,  (2) 학습이 끝날 때 이관 pass 가 도는 중(30초 sleep)이어도 루프를 죽이고
#   마지막 pass 를 한 번 더 돌린 뒤 바로 끝남,  (3) 루프·자식(sleep·python) 프로세스가 남지 않음,  (4) smoke 는 기본으로 이관 안 함.
set -u
D=$(mktemp -d); trap 'rm -rf "$D"' EXIT
SRC=$(cd "$(dirname "$0")/.." && pwd)/launch.sh
mkdir -p "$D/tools" "$D/ck"
echo 'import sys; sys.exit(0)' > "$D/tools/check_params.py"
# 가짜 이관: 첫 호출은 30초 걸리는 pass(학습 종료 시 죽어야 함), 그 뒤는 호출 기록 후 실패(rc 1).
cat > "$D/tools/ckpt_offload.py" <<PY
import os, sys, time
d = "$D"
open(d + "/calls", "a").write(" ".join(sys.argv[1:]) + "\n")
if not os.path.exists(d + "/slept"):
    open(d + "/slept", "w").close(); time.sleep(30)
sys.exit(1)
PY
mk_tail() {  # $1 = SMOKE
  { echo 'set -euo pipefail'; echo "HERE=$D SMOKE=$1 CKPT_DIR=$D/ck LOG=$D/log PARAM_KEY=x PARAM_WAIT=1 RUN_NAME=r"
    echo 'CMD=(bash -c "sleep \$FAKE_SLEEP; exit \$FAKE_RC")'; echo 'export FAKE_RC FAKE_SLEEP'
    sed -n '/^"\${CMD\[@\]}" > >(tee/,$p' "$SRC"; } > "$D/tail$1.sh"
}
mk_tail 0; mk_tail 5
fail=0
for rc in 0 7; do
  rm -f "$D/calls" "$D/slept"
  t0=$(date +%s)
  FAKE_RC=$rc FAKE_SLEEP=3 OFFLOAD_EVERY=1 OFFLOAD_S3_ROOT=s3://b/_test bash "$D/tail0.sh" >"$D/out" 2>&1; got=$?
  dt=$(( $(date +%s) - t0 ))
  n=$(wc -l < "$D/calls" 2>/dev/null || echo 0)
  echo "fake trainer rc=$rc -> launch tail exit=$got, ${dt}s, offload calls=$n ($(tail -1 "$D/calls" 2>/dev/null))"
  [ "$got" = "$rc" ] || fail=1
  [ "$dt" -lt 20 ] || { echo "  마지막 pass 전에 진행 중이던 pass 를 못 죽였다"; fail=1; }
  [ "$n" -ge 2 ] || { echo "  마지막 pass 가 안 돌았다"; fail=1; }
  grep -q "$D/ck s3://b/_test/r" "$D/calls" || { echo "  이관 인자 틀림"; fail=1; }
done
sleep 1
[ -z "$(pgrep -f "$D/" || true)" ] || { echo "이관 루프/자식 프로세스 남음:"; pgrep -af "$D/"; fail=1; }
rm -f "$D/calls"
FAKE_RC=0 FAKE_SLEEP=0 OFFLOAD_EVERY=1 SMOKE_CKPT=1 bash "$D/tail5.sh" >"$D/out" 2>&1
[ ! -s "$D/calls" ] || { echo "smoke 가 기본으로 이관했다"; fail=1; }
[ "$fail" = 0 ] && echo PASS || { echo FAIL; cat "$D/out"; exit 1; }
