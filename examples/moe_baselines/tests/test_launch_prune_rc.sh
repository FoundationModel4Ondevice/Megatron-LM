#!/bin/bash
# launch.sh 꼬리(학습 실행 이후)를 떼어 가짜 학습기·실패하는 prune 으로 돌려 종료코드 == 학습 rc 인지 확인.
set -u
D=$(mktemp -d); trap 'rm -rf "$D"' EXIT
SRC=$(cd "$(dirname "$0")/.." && pwd)/launch.sh
mkdir -p "$D/tools" "$D/ck"
echo 'import sys; sys.exit(0)' > "$D/tools/check_params.py"
echo 'import sys; sys.exit(1)' > "$D/tools/prune_ckpt.py"          # 항상 실패하는 prune
{ echo 'set -euo pipefail'; echo "HERE=$D SMOKE=0 CKPT_DIR=$D/ck LOG=$D/log PARAM_KEY=x PARAM_WAIT=1"
  echo 'CMD=(bash -c "exit $FAKE_RC")'; echo 'export FAKE_RC'
  sed -n '/^"\${CMD\[@\]}" > >(tee/,$p' "$SRC"; } > "$D/tail.sh"
fail=0
for rc in 0 7; do
  FAKE_RC=$rc PRUNE_EVERY=1 bash "$D/tail.sh" >"$D/out" 2>&1; got=$?
  echo "fake trainer rc=$rc -> launch tail exit=$got"; [ "$got" = "$rc" ] || fail=1
done
[ -z "$(pgrep -f "$D/ck" || true)" ] || { echo "prune 자식 프로세스 남음"; fail=1; }
[ "$fail" = 0 ] && echo PASS || { echo FAIL; cat "$D/out"; exit 1; }
